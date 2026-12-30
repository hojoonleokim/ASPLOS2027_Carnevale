// SiLU
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdint>
#include "maskedml_knobs.h"
#include <c10/util/Exception.h>
#include "trunc_ts.cuh"
#include "pini_ltz.cuh"
#include "aes_root.cuh"
#include "mask_stream.cuh"
#include <cstdlib>

using namespace maskedml::pini;

struct SiluPolyConsts {
    long long K0[10], K1[10];
    long long M0c, M1c, T1c, T2c;
};

struct SiluShortConsts {
    int K1[10], Kd[10];
    int M1, Md;
    unsigned int T1, T2;
    int lgS;
};

namespace silu_cc {
struct Blk16 { unsigned int w[16]; };
__device__ __noinline__ Blk16 gen_block(u64 nonce, u64 index, unsigned int ordinal) {
    unsigned int in[16];
    maskedml_chacha::chacha_state(maskedml_aes::AES_ROOT_RK, nonce, index, ordinal, in);
    Blk16 out;
    maskedml_chacha::chacha_block(in, out.w);
    return out;
}
struct Stream {
    u64 nonce, index;
    unsigned int ordinal, zero;
    int have;
    Blk16 b;
};
__device__ __forceinline__ void open(Stream* s, u64 nonce, u64 index) {
    s->zero = (nonce & MML_MASK_ZERO_BIT) ? 1u : 0u;
    s->nonce = nonce & ~MML_MASK_ZERO_BIT;
    s->index = index;
    s->ordinal = 0u;
    s->have = 0;
}
__device__ __forceinline__ unsigned int curand(Stream* s) {
    if (s->have == 0) {
        s->b = gen_block(s->nonce, s->index, s->ordinal++);
        s->have = 16;
    }
    const unsigned int v = maskedml_chacha::chacha_select(s->b.w, 16 - s->have);
    --s->have;
    return s->zero ? 0u : v;
}
__device__ __forceinline__ u64 random_u64(Stream* s) {
    const unsigned int hi = curand(s);
    const unsigned int lo = curand(s);
    return ((u64)hi << 32) | (u64)lo;
}
}  // namespace silu_cc

template <class RNG> struct silu_short_stream { typedef RNG type; };
template <> struct silu_short_stream<ChaChaStream> { typedef silu_cc::Stream type; };
template <class RNG>
__device__ __forceinline__ void silu_short_open(RNG* st, const MaskBlock<RNG>& mblk, u64 seed, u64 e) { mask_init(st, mblk, seed, e, 0); }
__device__ __forceinline__ void silu_short_open(silu_cc::Stream* st, const MaskBlock<ChaChaStream>&, u64 seed, u64 e) { silu_cc::open(st, seed, e); }

struct SiluBitShare { int lo; unsigned int hi; };
__device__ __forceinline__ SiluBitShare silu_bit_share(u64 c) {
    const int lo = (int)(unsigned int)c;
    return SiluBitShare{lo, (unsigned int)(c >> 32) + ((unsigned int)lo >> 31)};
}
__device__ __forceinline__ u64 silu_mad(u64 acc, const SiluBitShare& c, int k) {
    u64 p;
    asm("mad.wide.s32 %0, %1, %2, %3;" : "=l"(p) : "r"(c.lo), "r"(k), "l"(acc));
    return ((u64)((unsigned int)(p >> 32) + c.hi * (unsigned int)k) << 32) | (u64)(unsigned int)p;
}

template <class S> __device__ __forceinline__ unsigned int silu_ts_word(S* st) {
    if constexpr (mask_hw_lowered<S>::value) return 0u;
    else return curand(st);
}
template <class S> __device__ __forceinline__ void silu_ts(S* st, unsigned int w, u64 x0, u64 x1, int k, u64* q0, u64* q1) {
    if constexpr (mask_hw_lowered<S>::value) ts::ts_biased(st, x0, x1, k, q0, q1);
    else ts::ts1_biased(w, x0, x1, k, q0, q1);
}

template <class RNG> struct silu_short_cfg { static const int blocks = 2; static const bool roll = false; };
template <> struct silu_short_cfg<PhiloxStream> { static const int blocks = 4; static const bool roll = true; };
template <> struct silu_short_cfg<ChaChaStream> { static const int blocks = 4; static const bool roll = false; };
template <> struct silu_short_cfg<maskedml_aes::AesStream> { static const int blocks = 2; static const bool roll = true; };
#ifdef MASKEDML_ENABLE_HWFIFO
template <> struct silu_short_cfg<HwFifoStream> { static const int blocks = 4; static const bool roll = false; };
#endif

template <int UP, class RNG>
__global__ __launch_bounds__(256, silu_short_cfg<RNG>::blocks)
void silu_poly_kernel_short(const int64_t* __restrict__ x, const int64_t* __restrict__ up, int64_t* __restrict__ out, long long total,
                            const __grid_constant__ SiluShortConsts C, unsigned long long seed,
                            const int64_t* __restrict__ device_seeds, long long seed_offset, long long e_lo, long long e_hi) {
    MaskBlock<RNG> mblk;
    const long long e = e_lo + blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (e >= e_hi) return;
    typedef typename silu_short_stream<RNG>::type S;
    const u64 x0 = (u64)x[e], x1 = (u64)x[e + total];
    S st;
    silu_short_open(&st, mblk, device_seeds ? (u64)device_seeds[seed_offset] : seed, (u64)e);

    u64 o0, o1, u0, u1;
    {   // u = |x|
        const Share lt = ltz_st<32>(&st, x0, x1);
        pini_mul1(&st, (u64)1 - 2 * lt.s0, (u64)0 - 2 * lt.s1, x0, x1, &u0, &u1);
    }
    SiluBitShare c10, c11, c20, c21;
    u64 w00, w01, wt0, wt1;               // w0 = c1, wt = 1 - c2
    {
        u64 g0[2], g1[2], c0[2], c1[2];
        if constexpr (mask_hw_lowered<S>::value) {
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                ts::ts_biased(&st, u0 - (u64)(b == 0 ? C.T1 : C.T2), u1, 11, &g0[b], &g1[b]);
                const Share c = ltz_st<16>(&st, g0[b], g1[b]);
                c0[b] = c.s0;
                c1[b] = c.s1;
            }
        } else {
            g0[0] = (u64)(((unsigned int)u0 - C.T1) >> 11);
            g0[1] = (u64)(((unsigned int)u0 - C.T2) >> 11);
            g1[0] = g1[1] = (u64)(0u - ((0u - (unsigned int)u1) >> 11));
            ltz_lanes_st<2, 16>(&st, g0, g1, c0, c1);
        }
        c10 = silu_bit_share(c0[0]);
        c11 = silu_bit_share(c1[0]);
        c20 = silu_bit_share(c0[1]);
        c21 = silu_bit_share(c1[1]);
        w00 = c0[0];
        w01 = c1[0];
        wt0 = (u64)1 - c0[1];
        wt1 = (u64)0 - c1[1];
    }
    unsigned int h = silu_ts_word(&st);   // H0
    u64 wv0, wv1;
    {   // wv = (u - M) / 8, doubled in window 0
        const u64 m0 = silu_mad(silu_mad(0ull, c10, C.Md), c20, C.M1);
        const u64 m1 = silu_mad(silu_mad(0ull, c11, C.Md), c21, C.M1);
        u64 t0, t1;
        silu_ts(&st, h >> 19, u0 - m0 + 4, u1 - m1, 3, &t0, &t1);
        pini_mul1(&st, w00, w01, t0, t1, &o0, &o1);
        wv0 = t0 + o0;
        wv1 = t1 + o1;
    }
    u64 acc0 = silu_mad(silu_mad(0ull, c10, C.Kd[9]), c20, C.K1[9]);
    u64 acc1 = silu_mad(silu_mad(0ull, c11, C.Kd[9]), c21, C.K1[9]);
    const auto step = [&](int i) {
        pini_mul1(&st, acc0, acc1, wv0, wv1, &o0, &o1);
        silu_ts(&st, h, o0 + 32768ull, o1, 16, &acc0, &acc1);
        acc0 = silu_mad(silu_mad(acc0, c10, C.Kd[i]), c20, C.K1[i]);
        acc1 = silu_mad(silu_mad(acc1, c11, C.Kd[i]), c21, C.K1[i]);
    };
    if constexpr (silu_short_cfg<RNG>::roll) {
#pragma unroll 1
        for (int b = 8; b > 0; b -= 4) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                step(b - j);
                h = silu_ts_word(&st);
            }
        }
    } else {
#pragma unroll
        for (int i = 8; i > 0; --i) {
            step(i);
            h = silu_ts_word(&st);
        }
    }
    step(0);
    u64 xh0, xh1, uh0, uh1;
    silu_ts(&st, h >> 19, x0, x1, 1, &xh0, &xh1);
    silu_ts(&st, h >> 23, u0, u1, 1, &uh0, &uh1);
    pini_mul1(&st, wt0, wt1, uh0 - acc0, uh1 - acc1, &o0, &o1);
    u64 r0 = xh0 + acc0 + o0;
    u64 r1 = xh1 + acc1 + o1;
    pini_mul1(&st, r0, r1, (u64)up[e], (u64)up[e + total], &o0, &o1);
    silu_ts(&st, silu_ts_word(&st), o0, o1, C.lgS, &r0, &r1);
    out[e] = (int64_t)r0;
    out[e + total] = (int64_t)r1;
}

void silu_poly_cuda_launch(const int64_t* x, const int64_t* up, int64_t* out,
                           long long total, long long S,
                           const SiluPolyConsts& C, unsigned long long seed,
                           const int64_t* device_seeds, long long seed_offset,
                           cudaStream_t stream) {
    int threads = 256;
    if (const char* v = (MASKEDML_KNOB_STR_GET(_kn_maskedml_silu_poly_tpb, "MASKEDML_SILU_POLY_TPB"))) {
        int t = std::atoi(v);
        if (t == 64 || t == 128 || t == 256) threads = t;
    }
    long long blocks = (total + threads - 1) / threads;
    SiluShortConsts Q;
    bool fit = true;
    const auto fits = [&](long long v) { if (v != (long long)(int)v) fit = false; return (int)v; };
    for (int i = 0; i < 10; ++i) { Q.K1[i] = fits(C.K1[i]); Q.Kd[i] = fits(C.K0[i] - C.K1[i]); }
    Q.M1 = fits(C.M1c);
    Q.Md = fits(C.M0c - C.M1c);
    TORCH_CHECK(fit, "silu_poly: the coefficients must fit 32 bits");
    Q.T1 = (unsigned int)C.T1c;
    Q.T2 = (unsigned int)C.T2c;
    Q.lgS = __builtin_ctzll((unsigned long long)S);
    long long e_lo = 0, e_hi = total;
    MASKEDML_MASK_DISPATCH((
        silu_poly_kernel_short<1, RNGSEL>
            <<<(unsigned int)blocks, threads, mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
                x, up, out, total, Q, seed, device_seeds, seed_offset, e_lo, e_hi)));
}

MASKEDML_AES_ROOT_DEFINE
