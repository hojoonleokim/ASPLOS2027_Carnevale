// Elementwise product of two masked tensors
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdint>
#include "pini_core.cuh"
#include "trunc_ts.cuh"
#include "aes_root.cuh"
#include "mask_stream.cuh"
#include "mask_walk.cuh"

using maskedml::pini::pini_mul1;
using maskedml::pini::u64;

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

__device__ __forceinline__ long long fast_div64(long long n, const FastDiv64& fd) {
    if (fd.mul == 0ULL) return (long long)((unsigned long long)n >> fd.sh);
    return (long long)(__umul64hi((unsigned long long)n, fd.mul) >> fd.sh);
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

template <bool TS, class S>
__device__ __forceinline__ void pini_mul_ts1(S* st, u64 x0, u64 x1, u64 y0, u64 y1,
                                             int k, u64* o0, u64* o1) {
    if constexpr (TS) {
        u64 c0, c1;
        pini_mul1(st, x0, x1, y0, y1, &c0, &c1);
        ts::ts1_biased_st(st, c0, c1, k, o0, o1);
    } else {
        (void)k;
        pini_mul1(st, x0, x1, y0, y1, o0, o1);
    }
}

template <class RNG, bool TS, int HW_G> struct pini_mul_group {
    static const int value = mask_is_hwfifo<RNG>::value ? HW_G : walk_group<RNG, TS ? 3 : 2>::value;
};

struct PiniMulArgs {
    const int64_t* __restrict__ x;
    const int64_t* __restrict__ y;
    const int64_t* __restrict__ xs;
    int64_t* __restrict__ out;
    long long N, total;
    FastDiv64 fd_F, fd_yc, fd_xsc;
    long long Fy, Fs, y_coldiv;
    int k;
};
struct PiniMulIn { u64 x0, x1, y0, y1; };
template <bool TS> struct PiniMulElem {
    const PiniMulArgs& a;
    typedef PiniMulIn In;
    __device__ __forceinline__ In load(long long e) const {
        long long yidx0 = e, yidx1 = e + a.total;
        long long sidx0 = 0, sidx1 = 0;
        if (a.y_coldiv != 1 || a.xs != nullptr) {
            long long i, f;
            fast_divmod64(e, a.fd_F, i, f);
            if (a.y_coldiv != 1) {
                const long long fy = fast_div64(f, a.fd_yc);
                yidx0 = i * a.Fy + fy;
                yidx1 = (i + a.N) * a.Fy + fy;
            }
            if (a.xs != nullptr) {
                const long long fs = fast_div64(f, a.fd_xsc);
                sidx0 = i * a.Fs + fs;
                sidx1 = (i + a.N) * a.Fs + fs;
            }
        }
        u64 x0 = (u64)a.x[e], x1 = (u64)a.x[e + a.total];
        const u64 y0 = (u64)a.y[yidx0], y1 = (u64)a.y[yidx1];
        if (a.xs != nullptr) {
            x0 -= (u64)a.xs[sidx0];
            x1 -= (u64)a.xs[sidx1];
        }
        return In{x0, x1, y0, y1};
    }
    template <class S> __device__ __forceinline__ void operator()(S* st, long long e, const In& v) const {
        u64 o0, o1;
        pini_mul_ts1<TS>(st, v.x0, v.x1, v.y0, v.y1, a.k, &o0, &o1);
        a.out[e] = (int64_t)o0;
        a.out[e + a.total] = (int64_t)o1;
    }
};

template <class RNG>
__global__ void pini_mul_kernel(const int64_t* __restrict__ x,
                                const int64_t* __restrict__ y,
                                const int64_t* __restrict__ xs,
                                int64_t* __restrict__ out,
                                long long N, long long F,
                                FastDiv64 fd_F, FastDiv64 fd_yc, FastDiv64 fd_xsc,
                                long long Fy, long long Fs,
                                unsigned long long seed,
                                long long log2_div,
                                long long y_coldiv,
                                long long xs_coldiv,
                                const int64_t* __restrict__ device_seeds,
                                long long seed_offset,
                                const int64_t* __restrict__ ks) {
    MaskBlock<RNG> mblk((const unsigned int*)ks);
    (void)xs_coldiv;
    const long long total = N * F;
    const PiniMulArgs a{x, y, xs, out, N, total, fd_F, fd_yc, fd_xsc, Fy, Fs,
                        y_coldiv, (int)log2_div};
    if (device_seeds != nullptr) seed = (u64)device_seeds[seed_offset];
    if (log2_div > 0)
        mask_walk<RNG, pini_mul_group<RNG, true, 1>::value, 3>(
            mblk, seed, blockIdx.x, total, PiniMulElem<true>{a});
    else
        mask_walk<RNG, pini_mul_group<RNG, false, 1>::value, 2>(
            mblk, seed, blockIdx.x, total, PiniMulElem<false>{a});
}

template <class RNG>
static WalkGrid pini_mul_grid(long long total, bool rescale) {
    constexpr int HW_G = 1;
    return walk_grid<RNG>(total, rescale ? pini_mul_group<RNG, true, HW_G>::value
                                         : pini_mul_group<RNG, false, HW_G>::value);
}

void pini_mul_cuda_launch(const int64_t* x, const int64_t* y, const int64_t* xs,
                            int64_t* out, long long N, long long F,
                            unsigned long long seed, long long log2_div,
                            long long y_coldiv, long long xs_coldiv,
                            const int64_t* device_seeds, long long seed_offset,
                            cudaStream_t stream) {
    long long total = N * F;
    const FastDiv64 fd_F = make_fast_div64(F);
    const FastDiv64 fd_yc = make_fast_div64(y_coldiv);
    const FastDiv64 fd_xsc = make_fast_div64(xs_coldiv);
    const long long Fy = (y_coldiv > 1) ? (F / y_coldiv) : F;
    const long long Fs = (xs != nullptr && xs_coldiv > 1) ? (F / xs_coldiv) : F;
    MASKEDML_MASK_DISPATCH(({
        const WalkGrid g = pini_mul_grid<RNGSEL>(total, log2_div > 0);
        pini_mul_kernel<RNGSEL><<<g.blocks, g.threads,
            mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
            x, y, xs, out, N, F, fd_F, fd_yc, fd_xsc, Fy, Fs, seed, log2_div,
            y_coldiv, xs_coldiv, device_seeds, seed_offset, nullptr);
    }));
}

MASKEDML_AES_ROOT_DEFINE
