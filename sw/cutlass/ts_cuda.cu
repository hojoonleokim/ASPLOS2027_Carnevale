// Truncation of a tensor
#include "trunc_ts.cuh"
#include "aes_root.cuh"
#include "mask_stream.cuh"
#include "mask_walk.cuh"

using namespace ts;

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

__device__ __forceinline__ long long fast_rem64(long long n, const FastDiv64& fd) {
    if (fd.mul == 0ULL) return n & (fd.d - 1LL);
    const long long q = (long long)(__umul64hi((unsigned long long)n, fd.mul) >> fd.sh);
    return n - q * fd.d;
}

__device__ __forceinline__ unsigned long long ts_resolve_seed(
        unsigned long long host_seed, const int64_t* device_seeds,
        long long seed_offset) {
    return device_seeds
        ? (unsigned long long)device_seeds[seed_offset]
        : host_seed;
}

// mode: 0 = nonnegative, 1 = negative, 2 = any sign, 3 = any sign, to the nearest value
template <class RNG>
__device__ __forceinline__ void ts_mode(RNG* st,
                                        u64 x0, u64 x1, int k, int mode,
                                        u64* q0, u64* q1) {
    if (mode == 0) ts_nonneg(st, x0, x1, k, q0, q1);
    else if (mode == 1) ts_strictneg(st, x0, x1, k, q0, q1);
    else if (mode == 2) ts_biased(st, x0, x1, k, q0, q1);
    else ts_biased_rtn(st, x0, x1, k, q0, q1);
}

template <bool NOINLINE_REFILL>
__device__ __forceinline__ void ts_mode_philox(
        maskedml_philox::PhiloxContStream<NOINLINE_REFILL>* st,
        u64 x0, u64 x1, int k, int mode,
        u64* q0, u64* q1) {
#if MASKEDML_TRUNC_VARIANT
    const unsigned int w = (unsigned int)curand(st);
    (void)ts_rnd64(st);
    ts::ts_variant_mode(w, x0, x1, k, mode, q0, q1);
    return;
#endif
    const u64 bias = 1ULL << 62;
    u64 c, r;
    if (mode == 0) {
        c = x0; r = 0ULL - x1;
    } else if (mode == 1) {
        c = 0ULL - x0; r = x1;
    } else if (mode == 2) {
        c = x0 + bias; r = 0ULL - x1;
    } else {
        c = x0 + (1ULL << (k - 1)) + bias; r = 0ULL - x1;
    }
    u64 p0, p1;
    ts_core(st, c, r, k, &p0, &p1);
    if (mode == 1) {
        *q0 = 0ULL - p0;
        *q1 = 0ULL - p1;
    } else if (mode >= 2) {
        *q0 = p0 - (bias >> k);
        *q1 = p1;
    } else {
        *q0 = p0;
        *q1 = p1;
    }
}

template <class RNG>
__global__ void ts_apply_wide_kernel(const int64_t* __restrict__ x,
                                int64_t* __restrict__ out,
                                long long half, int k, int mode,
                                unsigned long long seed,
                                const int64_t* __restrict__ device_seeds,
                                long long seed_offset) {
    MaskBlock<RNG> mblk;
    constexpr int TS_CTA_ELEMS = 1024;
#ifdef MASKEDML_ENABLE_HW_LOWERING
    if constexpr (std::is_same<RNG, HwFifoStream>::value) {
        const int tid = (int)threadIdx.x;
        const long long blk_e0 = (long long)blockIdx.x * (long long)TS_CTA_ELEMS;
        const long long rem = half - blk_e0;
        const int blk_n = (rem > 0) ? (int)(rem < (long long)TS_CTA_ELEMS ? rem : (long long)TS_CTA_ELEMS) : 0;
        seed = ts_resolve_seed(seed, device_seeds, seed_offset);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int loc = j * 256 + tid;
            if (loc < blk_n) {
                const long long e = blk_e0 + (long long)loc;
                u64 x0 = (u64)x[e];
                u64 x1 = (u64)x[half + e];
                HwFifoStream st;
                mask_init(&st, mblk, seed, (unsigned long long)e, 0);
                u64 q0, q1;
                ts_mode(&st, x0, x1, k, mode, &q0, &q1);
                out[e] = (int64_t)q0;
                out[half + e] = (int64_t)q1;
            }
        }
        return;
    }
#endif
    if constexpr (mask_philox_stream<RNG>::value) {
        constexpr int PHX_CTA_ELEMS = 1024;
        const int tid = (int)threadIdx.x;
        const long long blk_e0 = (long long)blockIdx.x * (long long)PHX_CTA_ELEMS;
        const long long rem = half - blk_e0;
        const int blk_n = (rem > 0) ? (int)(rem < (long long)PHX_CTA_ELEMS ? rem : (long long)PHX_CTA_ELEMS) : 0;
        seed = ts_resolve_seed(seed, device_seeds, seed_offset);
        maskedml_philox::PhiloxContStream<false> st;
        st.init(seed, (u64)blockIdx.x * 256ULL + (u64)tid);
        if (blk_n == PHX_CTA_ELEMS) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const long long e = blk_e0 + (long long)(j * 256 + tid);
                u64 x0 = (u64)x[e];
                u64 x1 = (u64)x[half + e];
                u64 q0, q1;
                ts_mode_philox(&st, x0, x1, k, mode, &q0, &q1);
                out[e] = (int64_t)q0;
                out[half + e] = (int64_t)q1;
            }
        } else {
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const int loc = j * 256 + tid;
                if (loc < blk_n) {
                    const long long e = blk_e0 + (long long)loc;
                    u64 x0 = (u64)x[e];
                    u64 x1 = (u64)x[half + e];
                    u64 q0, q1;
                    ts_mode_philox(&st, x0, x1, k, mode, &q0, &q1);
                    st.reset_phase();
                    out[e] = (int64_t)q0;
                    out[half + e] = (int64_t)q1;
                }
            }
        }
        return;
    }
    constexpr int S_TS_WORDS = mask_philox_stream<RNG>::value ? 1 : (TS_CTA_ELEMS * 3);
    __shared__ unsigned int s_ts[S_TS_WORDS];
    const int tid = (int)threadIdx.x;
    const long long blk_e0 = (long long)blockIdx.x * (long long)TS_CTA_ELEMS;
    const long long rem = half - blk_e0;
    const int blk_n = (rem > 0) ? (int)(rem < (long long)TS_CTA_ELEMS ? rem : (long long)TS_CTA_ELEMS) : 0;
    seed = ts_resolve_seed(seed, device_seeds, seed_offset);
    ts_cta_fill_masks<RNG, TS_CTA_ELEMS>(s_ts, mblk, (u64)seed, (u64)blockIdx.x, blk_n);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int loc = j * 256 + tid;
        if (loc < blk_n) {
            const long long e = blk_e0 + (long long)loc;
            u64 x0 = (u64)x[e];
            u64 x1 = (u64)x[half + e];
            BufStreamS<3> st{&s_ts[loc * 3]};
            u64 q0, q1;
            ts_mode(&st, x0, x1, k, mode, &q0, &q1);
            out[e] = (int64_t)q0;
            out[half + e] = (int64_t)q1;
        }
    }
}

__global__ void ts_apply_philox_g1_kernel(const int64_t* __restrict__ x,
                                          int64_t* __restrict__ out,
                                          long long half, int k, int mode,
                                          unsigned long long seed,
                                          const int64_t* __restrict__ device_seeds,
                                          long long seed_offset) {
    const long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (e >= half) return;
    seed = ts_resolve_seed(seed, device_seeds, seed_offset);
    maskedml_philox::PhiloxContStream<false> st;
    st.init(seed, (u64)e);
    u64 q0, q1;
    ts_mode_philox(&st, (u64)x[e], (u64)x[half + e], k, mode, &q0, &q1);
    out[e] = (int64_t)q0;
    out[half + e] = (int64_t)q1;
}

template <class S>
__device__ __forceinline__ void ts1_mode(S* st, u64 x0, u64 x1, int k, int mode,
                                         u64* q0, u64* q1) {
#if MASKEDML_TRUNC_VARIANT
    ts::ts_variant_mode((unsigned int)curand(st), x0, x1, k, mode, q0, q1);
    return;
#endif
    const u64 bias = 1ULL << 62;
    u64 c, r;
    if (mode == 1) {
        c = 0ULL - x0; r = x1;
    } else {
        c = x0 + (mode == 0 ? 0ULL : mode == 2 ? bias : bias + (1ULL << (k - 1)));
        r = 0ULL - x1;
    }
    u64 p0, p1;
    if constexpr (mask_hw_lowered<S>::value) ts_core(st, c, r, k, &p0, &p1);
    else maskedml::pshort::ts1_core(c, r, k, curand(st), &p0, &p1);
    *q0 = mode == 1 ? 0ULL - p0 : p0 - (mode == 0 ? 0ULL : bias >> k);
    *q1 = mode == 1 ? 0ULL - p1 : p1;
}

template <class RNG, int W, int HW_G, bool SH = false> struct ts_group {
    static const int value = mask_is_hwfifo<RNG>::value ? HW_G : walk_group<RNG, W, SH>::value;
};

static const long long TS_SHARED_MAX = 32768, TS_EP_SHARED_MAX = 131072;

struct TsApplyArgs {
    const int64_t* __restrict__ x;
    int64_t* __restrict__ out;
    long long half;
    int k, mode;
    const int64_t* __restrict__ bias;     // bias, added to share 0, or null
    const int64_t* __restrict__ res;      // residual, or null
    FastDiv64 fd_ncols;
};
template <bool EP> struct TsApplyElem {
    const TsApplyArgs& a;
    struct In { u64 x0, x1, t0, t1; };
    __device__ __forceinline__ In load(long long e) const {
        In v{(u64)a.x[e], (u64)a.x[a.half + e], 0ULL, 0ULL};
        if constexpr (EP) {
            if (a.bias != nullptr) v.t0 = (u64)a.bias[fast_rem64(e, a.fd_ncols)];
            if (a.res != nullptr) {
                v.t0 += (u64)a.res[e];
                v.t1 = (u64)a.res[a.half + e];
            }
        }
        return v;
    }
    template <class S> __device__ __forceinline__ void operator()(S* st, long long e, const In& v) const {
        u64 q0, q1;
        ts1_mode(st, v.x0, v.x1, a.k, a.mode, &q0, &q1);
        if constexpr (EP) { q0 += v.t0; q1 += v.t1; }
        a.out[e] = (int64_t)q0;
        a.out[a.half + e] = (int64_t)q1;
    }
};

template <class RNG, bool SH>
__global__ void ts_apply_kernel(const int64_t* __restrict__ x,
                                int64_t* __restrict__ out,
                                long long half, int k, int mode,
                                unsigned long long seed,
                                const int64_t* __restrict__ device_seeds,
                                long long seed_offset) {
    MaskBlock<RNG> mblk;
    const TsApplyArgs a{x, out, half, k, mode, nullptr, nullptr, FastDiv64{1LL, 0ULL, 0}};
    mask_walk<RNG, ts_group<RNG, 1, 4, SH>::value, 1, SH>(
        mblk, ts_resolve_seed(seed, device_seeds, seed_offset), blockIdx.x, half,
        TsApplyElem<false>{a});
}

template <class RNG, bool SH>
__global__ void ts_apply_ep_kernel(const int64_t* __restrict__ x,
                                   int64_t* __restrict__ out,
                                   long long half, int k, int mode,
                                   unsigned long long seed,
                                   const int64_t* __restrict__ bias,
                                   const int64_t* __restrict__ res,
                                   FastDiv64 fd_ncols,
                                   const int64_t* __restrict__ device_seeds,
                                   long long seed_offset) {
    MaskBlock<RNG> mblk;
    const TsApplyArgs a{x, out, half, k, mode, bias, res, fd_ncols};
    mask_walk<RNG, ts_group<RNG, 1, 4, SH>::value, 1, SH>(
        mblk, ts_resolve_seed(seed, device_seeds, seed_offset), blockIdx.x, half,
        TsApplyElem<true>{a});
}

struct TsPubArgs {
    const int64_t* x;
    int64_t* out;
    long long half;
    int k, k2;
    unsigned long long cmul;
};
template <bool TWO> struct TsPubElem {
    const TsPubArgs& a;
    struct In { u64 x0, x1; };
    __device__ __forceinline__ In load(long long e) const { return In{(u64)a.x[e], (u64)a.x[a.half + e]}; }
    template <class S> __device__ __forceinline__ void operator()(S* st, long long e, const In& v) const {
        u64 q0, q1;
        ts1_biased_st(st, v.x0, v.x1, a.k, &q0, &q1);
        if constexpr (TWO) {
            u64 o0, o1;
            ts1_biased_st(st, q0 * a.cmul, q1 * a.cmul, a.k2, &o0, &o1);
            q0 = o0; q1 = o1;
        } else if (a.cmul != 0) {
            q0 *= a.cmul;
            q1 *= a.cmul;
        }
        a.out[e] = (int64_t)q0;
        a.out[a.half + e] = (int64_t)q1;
    }
};
template <class RNG, bool SH>
__global__ void ts_pub_kernel(const int64_t* __restrict__ x,
                              int64_t* __restrict__ out,
                              long long half, int k, unsigned long long seed,
                              long long cmul, int k2,
                              unsigned long long seed2,
                              const int64_t* __restrict__ device_seeds,
                              long long seed_offset) {
    MaskBlock<RNG> mblk;
    (void)seed2;
    seed = ts_resolve_seed(seed, device_seeds, seed_offset);
    const TsPubArgs a{x, out, half, k, k2, (unsigned long long)cmul};
    if (cmul != 0 && k2 > 0)
        mask_walk<RNG, ts_group<RNG, 2, 2, SH>::value, 2, SH>(mblk, seed, blockIdx.x, half, TsPubElem<true>{a});
    else
        mask_walk<RNG, ts_group<RNG, 1, 2, SH>::value, 1, SH>(mblk, seed, blockIdx.x, half, TsPubElem<false>{a});
}

template <class RNG, int W, int HW_G, bool SH> static WalkGrid ts_grid(long long half) {
    return walk_grid<RNG, SH>(half, ts_group<RNG, W, HW_G, SH>::value);
}

template <class RNG, bool SH, class... A> static void ts_apply_go(cudaStream_t stream, long long half, const A&... a) {
    const WalkGrid g = ts_grid<RNG, 1, 4, SH>(half);
    ts_apply_kernel<RNG, SH><<<g.blocks, g.threads, mask_smem<RNG>::words * sizeof(unsigned int), stream>>>(a...);
}
template <class RNG, bool SH, class... A> static void ts_apply_ep_go(cudaStream_t stream, long long half, const A&... a) {
    const WalkGrid g = ts_grid<RNG, 1, 4, SH>(half);
    ts_apply_ep_kernel<RNG, SH><<<g.blocks, g.threads, mask_smem<RNG>::words * sizeof(unsigned int), stream>>>(a...);
}
template <class RNG, bool SH, class... A> static void ts_pub_go(cudaStream_t stream, long long half, bool two, const A&... a) {
    const WalkGrid g = two ? ts_grid<RNG, 2, 2, SH>(half) : ts_grid<RNG, 1, 2, SH>(half);
    ts_pub_kernel<RNG, SH><<<g.blocks, g.threads, mask_smem<RNG>::words * sizeof(unsigned int), stream>>>(a...);
}
#define TS_GO(GO, RNG, LIMIT, ...)                                               \
    do {                                                                         \
        constexpr bool CAN = walk_shared<RNG, true>::value;                      \
        if (CAN && half <= (LIMIT)) GO<RNG, CAN>(stream, half, __VA_ARGS__);     \
        else                        GO<RNG, false>(stream, half, __VA_ARGS__);   \
    } while (0)

void ts_apply_launch(const int64_t* x, int64_t* out, long long half,
                     int k, int mode, unsigned long long seed,
                     const int64_t* device_seeds, long long seed_offset,
                     cudaStream_t stream) {
    int threads = 256;
    if (k <= TS1_MAX_K) {
        MASKEDML_MASK_DISPATCH(TS_GO(ts_apply_go, RNGSEL, TS_SHARED_MAX,
            x, out, half, k, mode, seed, device_seeds, seed_offset));
        return;
    }
    long long blocks = (half + 1023) / 1024;
    MASKEDML_MASK_DISPATCH(({
        if constexpr (mask_philox_stream<RNGSEL>::value) {
            if (half < 262144LL) {
                const long long b1 = (half + 255) / 256;
                ts_apply_philox_g1_kernel<<<(unsigned int)b1, threads, 0, stream>>>(
                    x, out, half, k, mode, seed, device_seeds, seed_offset);
            } else {
                ts_apply_wide_kernel<RNGSEL><<<(unsigned int)blocks, threads,
                                       mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
                    x, out, half, k, mode, seed, device_seeds, seed_offset);
            }
        } else {
            ts_apply_wide_kernel<RNGSEL><<<(unsigned int)blocks, threads,
                                   mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
                x, out, half, k, mode, seed, device_seeds, seed_offset);
        }
    }));
}

void ts_apply_ep_launch(const int64_t* x, int64_t* out, long long half,
                        int k, int mode, unsigned long long seed,
                        const int64_t* bias, const int64_t* res,
                        long long ncols, const int64_t* device_seeds,
                        long long seed_offset, cudaStream_t stream) {
    const FastDiv64 fd_ncols = make_fast_div64(ncols > 0 ? ncols : 1LL);
    MASKEDML_MASK_DISPATCH(TS_GO(ts_apply_ep_go, RNGSEL, TS_EP_SHARED_MAX,
        x, out, half, k, mode, seed, bias, res, fd_ncols, device_seeds, seed_offset));
}

void ts_pub_launch(const int64_t* x, int64_t* out, long long half, int k,
                   unsigned long long seed, long long cmul, int k2,
                   unsigned long long seed2, const int64_t* device_seeds,
                   long long seed_offset, cudaStream_t stream) {
    const bool two = cmul != 0 && k2 > 0;
    MASKEDML_MASK_DISPATCH(TS_GO(ts_pub_go, RNGSEL, TS_SHARED_MAX, two,
        x, out, half, k, seed, cmul, k2, seed2, device_seeds, seed_offset));
}

MASKEDML_AES_ROOT_DEFINE
