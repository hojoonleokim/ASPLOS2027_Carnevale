// Exponential function and logarithm of the training loss
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdint>

#include "pini_core.cuh"
#include "trunc_ts.cuh"
#include "aes_root.cuh"
#include "mask_stream.cuh"
#include "pini_short.cuh"

using maskedml::pini::pini_mul1;
using maskedml::pini::u64;

template <bool NONNEG, class RNG>
__device__ __forceinline__ void loss_mul_ts(RNG* stc, u64 x0, u64 x1, u64 y0, u64 y1,
                                            int Sk, u64* o0, u64* o1) {
    u64 c0, c1;
    pini_mul1(stc, x0, x1, y0, y1, &c0, &c1);
    if constexpr (NONNEG) ts::ts1_nonneg_st(stc, c0, c1, Sk, o0, o1);
    else                  ts::ts1_biased_st(stc, c0, c1, Sk, o0, o1);
}

template <class RNG>
__device__ __forceinline__ void loss_ts2_biased(RNG* st, u64 x0, u64 x1, int k, u64* q0, u64* q1) {
    if constexpr (mask_hw_lowered<RNG>::value) {
        ts::ts_biased(st, x0, x1, k, q0, q1);
    } else {
        const unsigned int w0 = curand(st), w1 = curand(st);
        u64 a0, a1;
        maskedml::pshort::ts2_core(x0 + (1ULL << 62), (u64)0 - x1, k, w0, w1, &a0, &a1);
        *q0 = a0 - (1ULL << (62 - k));
        *q1 = a1;
    }
}

struct SeedPack { u64 s[48]; };
struct CoefPack { long long c[8]; };

// Exponential function
template <class RNG>
__device__ __forceinline__ void exp_chain1(int T, long long S, int Sk, int pk,
                                           RNG* stc, u64 x0, u64 x1,
                                           u64* o0, u64* o1) {
    u64 y0, y1;
    ts::ts1_biased_st(stc, x0, x1, pk, &y0, &y1);
    y0 += (u64)S;
    for (int t = 0; t < T; ++t) {
        loss_mul_ts<true>(stc, y0, y1, y0, y1, Sk, &y0, &y1);
    }
    *o0 = y0; *o1 = y1;
}

template <class RNG, bool ONE>
__global__ void exp_chain_kernel(const int64_t* __restrict__ x,
                                 int64_t* __restrict__ out,
                                 long long N, long long F, int T, long long S,
                                 long long prediv, SeedPack sp,
                                 const int64_t* __restrict__ sd, long long sbase) {
    MaskBlock<RNG> mblk;
    if (sd) for (int t = 0; t < T; ++t) sp.s[t] = (u64)sd[sbase + t];
    long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (e >= N * F) return;
    long long i = e / F, f = e % F;
    const int Sk = 63 - __clzll((u64)S);
    const int pk = 63 - __clzll((u64)prediv);
    RNG stc;
    mask_init(&stc, mblk, sp.s[0],
              (unsigned long long)e, 0);
    u64 y0, y1;
    exp_chain1(T, S, Sk, pk, &stc,
               (u64)x[i * F + f], (u64)x[(i + N) * F + f], &y0, &y1);
    out[i * F + f] = (int64_t)y0;
    out[(i + N) * F + f] = (int64_t)y1;
}

template <class RNG, bool ONE>
__global__ void log_chain_kernel(const int64_t* __restrict__ x,
                                 int64_t* __restrict__ out,
                                 long long N, long long F, int T, int order,
                                 int expT, long long S, long long prediv,
                                 long long c120,
                                 CoefPack cp, SeedPack sp, int n_seeds,
                                 const int64_t* __restrict__ sd, long long sbase) {
    MaskBlock<RNG> mblk;
    if (sd) for (int t = 0; t < n_seeds; ++t) sp.s[t] = (u64)sd[sbase + t];
    long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (e >= N * F) return;
    long long i = e / F, f = e % F;
    u64 x0 = (u64)x[i * F + f];
    u64 x1 = (u64)x[(i + N) * F + f];
    const int Sk = 63 - __clzll((u64)S);
    const int pk = 63 - __clzll((u64)prediv);

    RNG stc;
    mask_init(&stc, mblk, sp.s[0],
              (unsigned long long)e, 0);
    u64 t1_0, t1_1;
    loss_ts2_biased(&stc, x0 * (u64)c120, x1 * (u64)c120, 32, &t1_0, &t1_1);

    u64 b0 = (u64)0 - (x0 * 2 + (u64)S);
    u64 b1 = (u64)0 - (x1 * 2);
    u64 e0, e1;
    exp_chain1(expT, S, Sk, pk, &stc, b0, b1, &e0, &e1);
    u64 y0 = t1_0 - e0 * 20 + (u64)(3 * S);
    u64 y1 = t1_1 - e1 * 20;

    for (int it = 0; it < T; ++it) {
        u64 eh0, eh1;
        exp_chain1(expT, S, Sk, pk, &stc, (u64)0 - y0, (u64)0 - y1,
                   &eh0, &eh1);
        u64 m0, m1;
        loss_mul_ts<false>(&stc, x0, x1, eh0, eh1, Sk, &m0, &m1);
        u64 h0 = (u64)S - m0;
        u64 h1 = (u64)0 - m1;
        u64 acc0 = h0;
        u64 acc1 = h1;
        u64 hp0 = h0, hp1 = h1;
        for (int j = 0; j + 1 < order; ++j) {
            loss_mul_ts<false>(&stc, hp0, hp1, h0, h1, Sk, &hp0, &hp1);
            u64 a0, a1;
            ts::ts1_biased_st(&stc, hp0 * (u64)cp.c[j], hp1 * (u64)cp.c[j], Sk, &a0, &a1);
            acc0 += a0;
            acc1 += a1;
        }
        y0 -= acc0;
        y1 -= acc1;
    }
    out[i * F + f] = (int64_t)y0;
    out[(i + N) * F + f] = (int64_t)y1;
}

void exp_chain_cuda_launch(const int64_t* x, int64_t* out,
                           long long N, long long F, int T, long long S,
                           long long prediv, const unsigned long long* seeds,
                           const int64_t* sd, long long sbase, cudaStream_t stream) {
    SeedPack sp;
    for (int t = 0; t < T; ++t) sp.s[t] = seeds[t];
    long long total = N * F;
    int threads = 256;
    long long blocks = (total + threads - 1) / threads;
    MASKEDML_MASK_DISPATCH((
    exp_chain_kernel<RNGSEL, true><<<(unsigned int)blocks, threads,
                            mask_smem<RNGSEL>::words * sizeof(unsigned int),
                            stream>>>(
        x, out, N, F, T, S, prediv, sp, sd, sbase)));
}

void log_chain_cuda_launch(const int64_t* x, int64_t* out,
                           long long N, long long F, int T, int order, int expT,
                           long long S, long long prediv,
                           const long long* coeffs,
                           const unsigned long long* seeds, int n_seeds,
                           const int64_t* sd, long long sbase, cudaStream_t stream) {
    SeedPack sp;
    for (int t = 0; t < n_seeds; ++t) sp.s[t] = seeds[t];
    CoefPack cp;
    for (int j = 0; j + 1 < order; ++j) cp.c[j] = coeffs[j];
    const long long c120 = (long long)((((unsigned long long)1 << 32) + 60ULL) / 120ULL);
    long long total = N * F;
    int threads = 256;
    long long blocks = (total + threads - 1) / threads;
    MASKEDML_MASK_DISPATCH((
    log_chain_kernel<RNGSEL, true><<<(unsigned int)blocks, threads,
                            mask_smem<RNGSEL>::words * sizeof(unsigned int),
                            stream>>>(
        x, out, N, F, T, order, expT, S, prediv, c120, cp, sp, n_seeds, sd, sbase)));
}

MASKEDML_AES_ROOT_DEFINE
