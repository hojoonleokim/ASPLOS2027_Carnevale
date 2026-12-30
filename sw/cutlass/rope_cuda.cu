// Rotary embedding, and product with public factors
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdint>
#include "trunc_ts.cuh"
#include "aes_root.cuh"
#include "mask_stream.cuh"
#include "mask_walk.cuh"

typedef unsigned long long u64;

template <class RNG, int W> struct rope_group {
    static const int value = mask_is_hwfifo<RNG>::value ? 1 : walk_group<RNG, W, true>::value;
};

struct FastDiv64 {
    long long d;
    unsigned long long mul;
    int sh;
};

static inline FastDiv64 make_fast_div64(long long d) {
    FastDiv64 fd;
    if (d <= 1) { fd.d = 1; fd.mul = 0ULL; fd.sh = 0; return fd; }
    fd.d = d;
    unsigned long long ud = (unsigned long long)d;
    if ((ud & (ud - 1ULL)) == 0ULL) {
        fd.mul = 0ULL;
        fd.sh = __builtin_ctzll(ud);
        return fd;
    }
    int l = 63 - __builtin_clzll(ud);
    unsigned __int128 num = ((unsigned __int128)1 << (64 + l));
    fd.mul = (unsigned long long)((num + (unsigned __int128)ud - 1) / (unsigned __int128)ud);
    fd.sh = l;
    return fd;
}

__device__ __forceinline__ void fast_divmod64(
        long long n, const FastDiv64& fd, long long& q, long long& r) {
    if (fd.mul == 0ULL) {
        q = (long long)((unsigned long long)n >> fd.sh);
        r = n & (fd.d - 1LL);
    } else {
        q = (long long)(__umul64hi((unsigned long long)n, fd.mul) >> fd.sh);
        r = n - q * fd.d;
    }
}

struct RopeArgs {
    const int64_t* __restrict__ x;
    const int64_t* __restrict__ cs;
    const int64_t* __restrict__ sn;
    int64_t* __restrict__ out;
    long long half, S, D, B, sx0, sx1, sx2, sx3, C;
    int k;
    FastDiv64 fd_D, fd_S, fd_H;
};
struct RopeElem {
    const RopeArgs& a;
    struct In { u64 xv0, xv1, xr0, xr1, c0, c1, s0, s1; };
    __device__ __forceinline__ In load(long long i) const {
        const long long S = a.S, D = a.D, D2 = D / 2;
        long long d, s, h, b, q;
        fast_divmod64(i, a.fd_D, q, d);
        fast_divmod64(q, a.fd_S, q, s);
        fast_divmod64(q, a.fd_H, b, h);               // b in [0, B)
        const long long xb0 = b * a.sx0 + h * a.sx1 + s * a.sx2;
        const long long xb1 = (b + a.B) * a.sx0 + h * a.sx1 + s * a.sx2;
        const long long rd = (d < D2) ? d + D2 : d - D2;
        In v;
        v.xv0 = (u64)a.x[xb0 + d * a.sx3];
        v.xv1 = (u64)a.x[xb1 + d * a.sx3];
        v.xr0 = (u64)a.x[xb0 + rd * a.sx3];
        v.xr1 = (u64)a.x[xb1 + rd * a.sx3];
        const long long pc0 = ((a.C == 1 ? 0 : b) * S + s) * D + d;
        const long long pc1 = ((a.C == 1 ? 0 : (b + a.B)) * S + s) * D + d;
        v.c0 = (u64)a.cs[pc0]; v.c1 = (u64)a.cs[pc1];
        // The rotated half has a minus sign.
        const u64 neg = (d < D2) ? ~0ULL : 0ULL;
        v.s0 = ((u64)a.sn[pc0] ^ neg) - neg; v.s1 = ((u64)a.sn[pc1] ^ neg) - neg;
        return v;
    }
    template <class ST> __device__ __forceinline__ void operator()(ST* st, long long i, const In& v) const {
        u64 t10, t11, t20, t21;
        ts::ts1_biased_st(st, v.xv0 * v.c0, v.xv1 * v.c1, a.k, &t10, &t11);
        ts::ts1_biased_st(st, v.xr0 * v.s0, v.xr1 * v.s1, a.k, &t20, &t21);
        a.out[i] = (int64_t)(t10 + t20);
        a.out[i + a.half] = (int64_t)(t11 + t21);
    }
};
template <class RNG>
__global__ void rope_fused_kernel(const int64_t* __restrict__ x,
                                  const int64_t* __restrict__ cs,
                                  const int64_t* __restrict__ sn,
                                  int64_t* __restrict__ out,
                                  long long total,
                                  long long H, long long S, long long D,
                                  long long sx0, long long sx1,
                                  long long sx2, long long sx3,
                                  long long C, int k,
                                  unsigned long long seed,
                                  const int64_t* __restrict__ device_seeds,
                                  long long seed_offset,
                                  FastDiv64 fd_D, FastDiv64 fd_S, FastDiv64 fd_H) {
    MaskBlock<RNG> mblk;
    if (device_seeds != nullptr)
        seed = (u64)device_seeds[seed_offset];
    const long long half = total / 2;
    const RopeArgs a{x, cs, sn, out, half, S, D, total / (2 * D * S * H),
                     sx0, sx1, sx2, sx3, C, k, fd_D, fd_S, fd_H};
    mask_walk<RNG, rope_group<RNG, 2>::value, 2, true>(
        mblk, seed ^ ts::TS_SEED_DOMAIN, blockIdx.x, half, RopeElem{a});
}

struct PubmulArgs {
    const int64_t* __restrict__ x;
    const int64_t* __restrict__ g;
    int64_t* __restrict__ out;
    long long half, gn, half_mod;
    int k;
    FastDiv64 fd_gn;
};
struct PubmulElem {
    const PubmulArgs& a;
    struct In { u64 x0, x1, g0, g1; };
    __device__ __forceinline__ In load(long long i) const {
        long long q, r0, r1;
        fast_divmod64(i, a.fd_gn, q, r0);
        r1 = r0 + a.half_mod;
        r1 -= (r1 >= a.gn) ? a.gn : 0;
        return In{(u64)a.x[i], (u64)a.x[i + a.half], (u64)a.g[r0], (u64)a.g[r1]};
    }
    template <class ST> __device__ __forceinline__ void operator()(ST* st, long long i, const In& v) const {
        u64 q0, q1;
        ts::ts1_biased_st(st, v.x0 * v.g0, v.x1 * v.g1, a.k, &q0, &q1);
        a.out[i] = (int64_t)q0;
        a.out[i + a.half] = (int64_t)q1;
    }
};
template <class RNG>
__global__ void pubmul_div_kernel(const int64_t* __restrict__ x,
                                  const int64_t* __restrict__ g,
                                  int64_t* __restrict__ out,
                                  long long total, long long gn, int k,
                                  unsigned long long seed,
                                  const int64_t* __restrict__ device_seeds,
                                  long long seed_offset,
                                  FastDiv64 fd_gn, long long half_mod) {
    MaskBlock<RNG> mblk;
    if (device_seeds != nullptr)
        seed = (u64)device_seeds[seed_offset];
    const PubmulArgs a{x, g, out, total / 2, gn, half_mod, k, fd_gn};
    mask_walk<RNG, rope_group<RNG, 1>::value, 1, true>(
        mblk, seed ^ ts::TS_SEED_DOMAIN, blockIdx.x, total / 2, PubmulElem{a});
}

void rope_fused_launch(const int64_t* x, const int64_t* cs, const int64_t* sn,
                       int64_t* out, long long total,
                       long long H, long long S, long long D,
                       long long sx0, long long sx1, long long sx2,
                       long long sx3, long long C, long long div,
                       unsigned long long seed,
                       const int64_t* device_seeds, long long seed_offset,
                       cudaStream_t stream) {
    if (total <= 0) return;
    int k = 0;
    while ((1LL << k) < div) k++;
    MASKEDML_MASK_DISPATCH(({
        const WalkGrid g_ = walk_grid<RNGSEL, true>(total / 2, rope_group<RNGSEL, 2>::value);
        rope_fused_kernel<RNGSEL><<<g_.blocks, g_.threads,
            mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
            x, cs, sn, out, total, H, S, D, sx0, sx1, sx2, sx3, C, k, seed,
            device_seeds, seed_offset, make_fast_div64(D), make_fast_div64(S),
            make_fast_div64(H));
    }));
}

void pubmul_div_launch(const int64_t* x, const int64_t* g, int64_t* out,
                       long long total, long long gn, long long div,
                       unsigned long long seed,
                       const int64_t* device_seeds, long long seed_offset,
                       cudaStream_t stream) {
    if (total <= 0 || gn <= 0) return;
    int k = 0;
    while ((1LL << k) < div) k++;
    MASKEDML_MASK_DISPATCH(({
        const WalkGrid g_ = walk_grid<RNGSEL, true>(total / 2, rope_group<RNGSEL, 1>::value);
        pubmul_div_kernel<RNGSEL><<<g_.blocks, g_.threads,
            mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
            x, g, out, total, gn, k, seed, device_seeds, seed_offset,
            make_fast_div64(gn), (total / 2) % gn);
    }));
}

MASKEDML_AES_ROOT_DEFINE
