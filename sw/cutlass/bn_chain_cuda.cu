// Batch normalization (forward and backward), average pooling, and sharing of an input
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <type_traits>
#include "pini_core.cuh"
#include "pini_binary.cuh"
#include "pini_ltz.cuh"
#include "trunc_ts.cuh"
#include "aes_root.cuh"
#include "mask_stream.cuh"

using maskedml::pini::pini_mul1;
using maskedml::pini::u64;

__device__ __forceinline__ u64 pub_trunc_div(u64 v, long long d) {
    long long sv = (long long)v;
    long long q = sv / d;
    return (u64)q;
}

// Public divisor 2^p * q with odd q
struct DivPlan { int p; u64 cq; };

template <class RNG>
struct bn_is_heavy_cipher : std::false_type {};
template <int G, bool R>
struct bn_is_heavy_cipher<maskedml_chacha::ChaChaStreamG<G, R>> : std::true_type {};
template <> struct bn_is_heavy_cipher<maskedml_aes::AesStream> : std::true_type {};

template <class RNG>
struct bn_is_aes : std::false_type {};
template <> struct bn_is_aes<maskedml_aes::AesStream> : std::true_type {};

template <class RNG> struct bn_thread_stream {
    typedef RNG type;
    static __device__ __forceinline__ void init(type* st, const MaskBlock<RNG>& mblk, u64 seed, u64 index) {
        mask_init(st, mblk, seed, index, 0);
    }
};
template <int G, bool R> struct bn_thread_stream<maskedml_philox::PhiloxStreamG<G, R>> {
    typedef maskedml_philox::PhiloxContStream<false> type;
    static __device__ __forceinline__ void init(type* st, const MaskBlock<maskedml_philox::PhiloxStreamG<G, R>>&,
                                                u64 seed, u64 index) { st->init(seed, index); }
};

// Truncation by 2^k, 1 <= k <= 61, with two words (three in the lowered hardware build).
template <class RNG>
__device__ __forceinline__ void ts2_nonneg_st(RNG* st, u64 x0, u64 x1, int k, u64* q0, u64* q1) {
    if constexpr (mask_hw_lowered<RNG>::value) ts::ts_nonneg(st, x0, x1, k, q0, q1);
    else {
        const unsigned int w0 = curand(st);
        const unsigned int w1 = curand(st);
        maskedml::pshort::ts2_core((u64)x0, (u64)(0ULL - x1), k, w0, w1, q0, q1);
    }
}
template <class RNG>
__device__ __forceinline__ void ts2_biased_st(RNG* st, u64 x0, u64 x1, int k, u64* q0, u64* q1) {
    if constexpr (mask_hw_lowered<RNG>::value) ts::ts_biased(st, x0, x1, k, q0, q1);
    else {
        const u64 bias = 1ULL << 62;
        ts2_nonneg_st(st, x0 + bias, x1, k, q0, q1);
        *q0 -= bias >> k;
    }
}
// Product and truncation by S: 2 + 1 words.
template <class RNG>
__device__ __forceinline__ void bn_mul_ts1(RNG* st, u64 x0, u64 x1, u64 y0, u64 y1, int k, u64* o0, u64* o1) {
    u64 c0, c1;
    pini_mul1(st, x0, x1, y0, y1, &c0, &c1);
    ts::ts1_biased_st(st, c0, c1, k, o0, o1);
}

// Number of elements per thread that one pool of random words serves
static const int BN_MAX_TPB = 1024;
static const int BN_DOT_STEPS = 4, BN_SQ_STEPS = 8;
static const int BN_PHX_DOT = 2;                    // elements per turn of the Philox reduce loop
template <class RNG>
static size_t bn_pool_bytes(long long steps, long long threads, int w) {
    if (!bn_is_heavy_cipher<RNG>::value) return 0;
    return (size_t)((steps * threads * w + 15) / 16 * 16) * sizeof(unsigned int);
}
static long long bn_reduce_steps(long long total, long long blocks, long long threads, int max_steps) {
    const long long s = (total + blocks * threads - 1) / (blocks * threads);
    return s < max_steps ? s : max_steps;
}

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

struct ShapeDiv {
    long long F, C, S_sp;
    FastDiv64 fdF, fdC, fdS;
};

static ShapeDiv shape_div(long long F, long long C) {
    ShapeDiv D;
    D.F = F;
    D.C = C;
    D.S_sp = F / C;
    D.fdF = make_fast_div64(F);
    D.fdC = make_fast_div64(C);
    D.fdS = make_fast_div64(D.S_sp);
    return D;
}

__device__ __forceinline__ void bn_decode_idx(
        long long e, const ShapeDiv& D, bool cl,
        long long& i, long long& m, long long& c, long long& f) {
    fast_divmod64(e, D.fdF, i, m);
    if (cl) {
        long long sp;
        fast_divmod64(m, D.fdC, sp, c);
        f = (D.fdS.mul == 0ULL) ? ((c << D.fdS.sh) + sp) : (c * D.S_sp + sp);
    } else {
        f = m;
        c = fast_div64(f, D.fdS);
    }
}

struct StatsFin {
    const int64_t* rm; const int64_t* rv;
    int64_t* stats; int64_t* nrm; int64_t* nrv;
    long long cnt; DivPlan plCnt, plCntS, plS; long long S; int k;
    long long eps_i, c_new, c_old, c_unbias; u64 seed_msq;
    bool secret_stats;
};

struct BwdFin {
    const int64_t* rho; const int64_t* gamma;
    int64_t* stats; int64_t* gw;
    long long c_mul; DivPlan plD, plS; u64 seed_rho2, seed_ps, seed_gw, seed_gs;
    bool secret_gamma;
};

template <class RNG>
__device__ __forceinline__ void bn_stats_finalize_short(
        const MaskBlock<RNG>& mblk,
        long long c, const u64* __restrict__ sum_x, const u64* __restrict__ sum_x2,
        long long C, const StatsFin& P);
template <class RNG>
__device__ __forceinline__ void bn_bwd_smalls_short(
        const MaskBlock<RNG>& mblk,
        long long c, const u64* __restrict__ sum_g, const u64* __restrict__ sum_dot,
        long long C, const BwdFin& P);

__device__ __forceinline__ void bn_consume(const u64* __restrict__ acc,
                                           u64* __restrict__ sh, long long C4) {
    for (int j = threadIdx.x; j < C4; j += blockDim.x) sh[j] = acc[j];
    __syncthreads();
}
__device__ __forceinline__ void bn_reset(u64* __restrict__ acc, long long C4) {
    for (int j = threadIdx.x; j < C4; j += blockDim.x) acc[j] = 0;
}

__device__ __forceinline__ bool bn_cta_arrive_and_consume(
        u64* __restrict__ acc,
        unsigned int* __restrict__ done_cnt,
        u64* __restrict__ sh,
        long long C4) {
    __syncthreads();
    for (int j = threadIdx.x; j < C4; j += blockDim.x) atomicAdd(&acc[j], sh[j]);
    __threadfence();
    __syncthreads();
    __shared__ int is_last;
    if (threadIdx.x == 0) {
        unsigned int old = atomicAdd(done_cnt, 1u);
        if (old == (unsigned int)gridDim.x - 1u) {
            atomicExch(done_cnt, 0u);
            is_last = 1;
        } else {
            is_last = 0;
        }
    }
    __syncthreads();
    if (!is_last) return false;
    for (int j = threadIdx.x; j < C4; j += blockDim.x) {
        sh[j] = atomicExch(&acc[j], 0ULL);
    }
    __syncthreads();
    return true;
}

template <bool WITH_RELU> struct bn_dot_words { static const int value = WITH_RELU ? 5 : 3; };
template <bool WITH_RELU, class S>
__device__ __forceinline__ void bn_dot_one(
        S* st, const int64_t* __restrict__ g, const int64_t* __restrict__ relu_mask, int64_t* __restrict__ g_masked,
        const int64_t* __restrict__ x, long long idx0, long long idx1, u64 mu0, u64 mu1, int k,
        u64* g0, u64* g1, u64* d0, u64* d1) {
    *g0 = (u64)g[idx0];
    *g1 = (u64)g[idx1];
    if constexpr (WITH_RELU) {
        u64 gm0, gm1;
        pini_mul1(st, *g0, *g1, (u64)relu_mask[idx0], (u64)relu_mask[idx1], &gm0, &gm1);
        g_masked[idx0] = (int64_t)gm0;
        g_masked[idx1] = (int64_t)gm1;
        *g0 = gm0;
        *g1 = gm1;
    }
    bn_mul_ts1(st, *g0, *g1, (u64)x[idx0] - mu0, (u64)x[idx1] - mu1, k, d0, d1);
}

template <bool WITH_RELU, class RNG>
__device__ __forceinline__ void bn_bwd_reduce_core_short(
        const MaskBlock<RNG>& mblk,
        const int64_t* __restrict__ g,
        const int64_t* __restrict__ relu_mask,
        int64_t* __restrict__ g_masked,
        const int64_t* __restrict__ x,
        const int64_t* __restrict__ mu,
        u64* __restrict__ sh, unsigned int* __restrict__ pool,
        long long N, const ShapeDiv& D, u64 seed, int k, bool cl) {
    constexpr int W = bn_dot_words<WITH_RELU>::value;
    const long long C = D.C;
    for (int j = threadIdx.x; j < 4 * C; j += blockDim.x) sh[j] = 0;
    __syncthreads();
    const long long total = N * D.F;
    const long long stride = (long long)gridDim.x * blockDim.x;
    const bool fast_cl = (cl && C <= blockDim.x && (blockDim.x % (unsigned int)C) == 0);
    const long long c_fix = fast_cl ? (long long)(threadIdx.x % (unsigned int)C) : 0LL;
    const u64 mu0_fix = fast_cl ? (u64)mu[c_fix] : 0ULL;
    const u64 mu1_fix = fast_cl ? (u64)mu[C + c_fix] : 0ULL;
    u64 sg0 = 0, sg1 = 0, sd0 = 0, sd1 = 0;
    auto element = [&](auto* st, long long e) {
        u64 g0, g1, d0, d1;
        if (fast_cl) {
            bn_dot_one<WITH_RELU>(st, g, relu_mask, g_masked, x, e, e + total, mu0_fix, mu1_fix, k, &g0, &g1, &d0, &d1);
            sg0 += g0;
            sg1 += g1;
            sd0 += d0;
            sd1 += d1;
        } else {
            long long i, m, c, f;
            bn_decode_idx(e, D, cl, i, m, c, f);
            bn_dot_one<WITH_RELU>(st, g, relu_mask, g_masked, x, e, e + total, (u64)mu[c], (u64)mu[C + c], k, &g0, &g1, &d0, &d1);
            atomicAdd(&sh[c], g0);
            atomicAdd(&sh[C + c], g1);
            atomicAdd(&sh[2 * C + c], d0);
            atomicAdd(&sh[3 * C + c], d1);
        }
    };
    if constexpr (bn_is_heavy_cipher<RNG>::value) {
        u64 chunk = (u64)blockIdx.x;
        for (long long e0 = blockIdx.x * (long long)blockDim.x; e0 < total; e0 += BN_DOT_STEPS * stride, chunk += (u64)gridDim.x) {
            if (chunk >= (u64)gridDim.x) __syncthreads();        // the last readers of the previous round are done
            int n = 0;                                           // elements of this block in this round
            #pragma unroll
            for (int j = 0; j < BN_DOT_STEPS; ++j) {
                const long long left = total - (e0 + j * stride);
                if (left > 0) n = j * (int)blockDim.x + (left < (long long)blockDim.x ? (int)left : (int)blockDim.x);
            }
            mask_cta_fill<RNG, W, BN_DOT_STEPS * BN_MAX_TPB>(pool, mblk, seed, chunk, n);
            #pragma unroll 1
            for (int j = 0; j < BN_DOT_STEPS; ++j) {
                const int loc = j * (int)blockDim.x + (int)threadIdx.x;
                if (loc >= n) break;
                BufStreamS<W> st{pool + loc * W};
                element(&st, e0 + j * stride + (long long)threadIdx.x);
            }
        }
    } else {
        const u64 tid_g = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
        typename bn_thread_stream<RNG>::type st;
        bn_thread_stream<RNG>::init(&st, mblk, seed, tid_g);
        long long e = (long long)tid_g;
        if constexpr (mask_philox_stream<RNG>::value) {
            for (; e + (BN_PHX_DOT - 1) * stride < total; e += BN_PHX_DOT * stride) {
                #pragma unroll
                for (int u = 0; u < BN_PHX_DOT; ++u) element(&st, e + u * stride);
                st.reset_phase();
            }
            #pragma unroll 1
            for (; e < total; e += stride) {
                element(&st, e);
                st.reset_phase();
            }
        } else {
            for (; e < total; e += stride) element(&st, e);
        }
    }
    if (fast_cl) {
        atomicAdd(&sh[c_fix], sg0);
        atomicAdd(&sh[C + c_fix], sg1);
        atomicAdd(&sh[2 * C + c_fix], sd0);
        atomicAdd(&sh[3 * C + c_fix], sd1);
    }
}

template <bool WITH_RELU, class RNG, bool SHORT>
__global__ void bn_bwd_reduce_kernel(
        const int64_t* __restrict__ g,
        const int64_t* __restrict__ relu_mask,
        int64_t* __restrict__ g_masked,
        const int64_t* __restrict__ x,
        const int64_t* __restrict__ mu,
        u64* __restrict__ acc,
        long long N, ShapeDiv D,
        u64 seed_rmul, u64 seed_dot, DivPlan plS, bool cl,
        const int64_t* __restrict__ sd,
        long long sbase_rmul, long long sbase) {
    extern __shared__ unsigned int bn_smem[];
    MaskBlock<RNG> mblk;
    if (sd) {
        seed_dot = (u64)sd[sbase + 0];
    }
    const long long C = D.C;
    u64* sh = (u64*)(bn_smem + mask_smem<RNG>::words);   // [4*C]: g0,g1,dot0,dot1
    bn_bwd_reduce_core_short<WITH_RELU, RNG>(
        mblk, g, relu_mask, g_masked, x, mu, sh, (unsigned int*)(sh + 4 * C), N, D, seed_dot, plS.p, cl);
    __syncthreads();
    for (int j = threadIdx.x; j < 4 * C; j += blockDim.x) atomicAdd(&acc[j], sh[j]);
}

template <class RNG, bool SHORT>
__global__ void bn_bwd_fin_kernel(
        u64* __restrict__ acc,
        u64* __restrict__ sum_g,
        long long C, BwdFin P,
        const int64_t* __restrict__ sd,
        long long sbase) {
    extern __shared__ unsigned int bn_smem[];
    MaskBlock<RNG> mblk;
    if (sd) {
        P.seed_rho2 = (u64)sd[sbase + 1];
    }
    u64* sh = (u64*)(bn_smem + mask_smem<RNG>::words);   // [4*C]
    bn_consume(acc, sh, 4 * C);
    bn_reset(acc, 4 * C);
    for (int j = threadIdx.x; j < 2 * C; j += blockDim.x) sum_g[j] = sh[j];
    for (long long c = threadIdx.x; c < C; c += blockDim.x) {
        bn_bwd_smalls_short<RNG>(mblk, c, sh, sh + 2 * C, C, P);
    }
}

template <bool WITH_RELU, class RNG, bool SHORT>
__global__ void bn_bwd_reduce_fin_kernel(
        const int64_t* __restrict__ g,
        const int64_t* __restrict__ relu_mask,
        int64_t* __restrict__ g_masked,
        const int64_t* __restrict__ x,
        const int64_t* __restrict__ mu,
        u64* __restrict__ acc,
        unsigned int* __restrict__ done_cnt,
        u64* __restrict__ sum_g,
        long long N, ShapeDiv D,
        u64 seed_rmul, u64 seed_dot, DivPlan plS, bool cl,
        BwdFin P,
        const int64_t* __restrict__ sd,
        long long sbase_rmul, long long sbase) {
    extern __shared__ unsigned int bn_smem[];
    MaskBlock<RNG> mblk;
    if (sd) {
        seed_dot    = (u64)sd[sbase + 0];
        P.seed_rho2 = (u64)sd[sbase + 1];
    }
    const long long C = D.C;
    u64* sh = (u64*)(bn_smem + mask_smem<RNG>::words);   // [4*C]: g0,g1,dot0,dot1
    bn_bwd_reduce_core_short<WITH_RELU, RNG>(
        mblk, g, relu_mask, g_masked, x, mu, sh, (unsigned int*)(sh + 4 * C), N, D, seed_dot, plS.p, cl);
    if (!bn_cta_arrive_and_consume(acc, done_cnt, sh, 4 * C)) return;
    for (int j = threadIdx.x; j < 2 * C; j += blockDim.x) sum_g[j] = sh[j];
    for (long long c = threadIdx.x; c < C; c += blockDim.x) {
        bn_bwd_smalls_short<RNG>(mblk, c, sh, sh + 2 * C, C, P);
    }
}

// Random words of one channel
template <class RNG, class F>
__device__ __forceinline__ void bn_with_channel_words(const MaskBlock<RNG>& mblk, u64 seed, long long c, F&& body) {
    if constexpr (bn_is_heavy_cipher<RNG>::value) {
        RegStream<16> ws;
        mask_predraw(&ws, mblk, seed, (u64)c, 0);
        body(&ws);
    } else {
        typename bn_thread_stream<RNG>::type st;
        bn_thread_stream<RNG>::init(&st, mblk, seed, (u64)c);
        body(&st);
    }
}

template <class RNG>
__device__ __forceinline__ void bn_bwd_smalls_short(
        const MaskBlock<RNG>& mblk,
        long long c, const u64* __restrict__ sum_g, const u64* __restrict__ sum_dot,
        long long C, const BwdFin& P) {
    const int k = P.plS.p, kd = P.plD.p;
    const u64 c_mul = (u64)P.c_mul;
    int64_t* stats = P.stats;
    bn_with_channel_words(mblk, P.seed_rho2, c, [&](auto* st) {
        u64 gm0, gm1, dpm0, dpm1, rr0, rr1, ps0, ps1, gw0, gw1, gs0, gs1;
        ts2_biased_st(st, sum_g[c] * c_mul, sum_g[C + c] * c_mul, kd, &gm0, &gm1);
        stats[c]     = (int64_t)gm0;
        stats[C + c] = (int64_t)gm1;
        ts2_biased_st(st, sum_dot[c] * c_mul, sum_dot[C + c] * c_mul, kd, &dpm0, &dpm1);
        const u64 r0 = (u64)P.rho[c], r1 = (u64)P.rho[C + c];
        bn_mul_ts1(st, r0, r1, r0, r1, k, &rr0, &rr1);
        bn_mul_ts1(st, dpm0, dpm1, rr0, rr1, k, &ps0, &ps1);
        stats[2 * C + c] = (int64_t)ps0;
        stats[3 * C + c] = (int64_t)ps1;
        bn_mul_ts1(st, sum_dot[c], sum_dot[C + c], r0, r1, k, &gw0, &gw1);
        P.gw[c]     = (int64_t)gw0;
        P.gw[C + c] = (int64_t)gw1;
        const u64 ga0 = (u64)P.gamma[c];
        if (P.secret_gamma) bn_mul_ts1(st, r0, r1, ga0, (u64)P.gamma[C + c], k, &gs0, &gs1);
        else                ts::ts1_biased_st(st, r0 * ga0, r1 * ga0, k, &gs0, &gs1);
        stats[4 * C + c] = (int64_t)gs0;
        stats[5 * C + c] = (int64_t)gs1;
    });
}

template <int W, class RNG, class F>
__device__ __forceinline__ void bn_apply_elements(const MaskBlock<RNG>& mblk, u64 seed, long long total, F&& one) {
    const long long blk_e0 = (long long)blockIdx.x * (2LL * (long long)blockDim.x);
    if constexpr (bn_is_heavy_cipher<RNG>::value) {
        extern __shared__ unsigned int bn_smem[];
        unsigned int* pool = bn_smem + mask_smem<RNG>::words;
        const long long left = total - blk_e0;
        const int n = left < 2LL * (long long)blockDim.x ? (int)left : 2 * (int)blockDim.x;
        mask_cta_fill<RNG, W, 2 * BN_MAX_TPB>(pool, mblk, seed, (u64)blockIdx.x, n);
        #pragma unroll 1
        for (int j = 0; j < 2; ++j) {
            const int loc = j * (int)blockDim.x + (int)threadIdx.x;
            if (loc >= n) break;
            BufStreamS<W> st{pool + loc * W};
            one(&st, blk_e0 + loc);
        }
    } else {
        typename bn_thread_stream<RNG>::type st;
        bn_thread_stream<RNG>::init(&st, mblk, seed, (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const long long e = blk_e0 + (long long)j * (long long)blockDim.x + (long long)threadIdx.x;
            if (e >= total) break;
            one(&st, e);
        }
    }
}

template <class RNG, bool SHORT>
__global__ void bn_bwd_apply_kernel(const int64_t* __restrict__ g,
                                    const int64_t* __restrict__ x,
                                    const int64_t* __restrict__ mu,
                                    const int64_t* __restrict__ stats, // [6,C]
                                    int64_t* __restrict__ out,
                                    long long N, ShapeDiv D,
                                    u64 seed_proj, u64 seed_gi,
                                    DivPlan plS, bool cl,
                                    const int64_t* __restrict__ sd,
                                    long long sbase) {
    MaskBlock<RNG> mblk;
    if (sd) {
        seed_proj = (u64)sd[sbase + 3];
    }
    const long long total = N * D.F;
    const long long C = D.C;
    // 6 words per element: (2 + 1) + (2 + 1)
    bn_apply_elements<6>(mblk, seed_proj, total, [&](auto* st, long long e) {
        long long i, m, c, f;
        bn_decode_idx(e, D, cl, i, m, c, f);
        const long long idx0 = e, idx1 = e + total;
        u64 p0, p1, o0, o1;
        bn_mul_ts1(st, (u64)x[idx0] - (u64)mu[c], (u64)x[idx1] - (u64)mu[C + c],
                   (u64)stats[2 * C + c], (u64)stats[3 * C + c], plS.p, &p0, &p1);
        bn_mul_ts1(st, (u64)g[idx0] - p0 - (u64)stats[c], (u64)g[idx1] - p1 - (u64)stats[C + c],
                   (u64)stats[4 * C + c], (u64)stats[5 * C + c], plS.p, &o0, &o1);
        out[idx0] = (int64_t)o0;
        out[idx1] = (int64_t)o1;
    });
}

template <class RNG, bool POOL>
__device__ __forceinline__ void bn_stats_reduce_core(
        const MaskBlock<RNG>& mblk,
        const int64_t* __restrict__ x,
        u64* __restrict__ sh,
        long long N, ShapeDiv D,
        u64 seed_sq, bool cl) {
    const long long C = D.C;
    for (int j = threadIdx.x; j < 4 * C; j += blockDim.x) sh[j] = 0;
    __syncthreads();
    const long long total = N * D.F;
    const long long stride = (long long)gridDim.x * blockDim.x;
    if constexpr (POOL && bn_is_heavy_cipher<RNG>::value) {
        unsigned int* pool = (unsigned int*)(sh + 4 * C);
        const bool fast_cl = (cl && C <= blockDim.x && (blockDim.x % (unsigned int)C) == 0);
        const long long c_fix = fast_cl ? (long long)(threadIdx.x % (unsigned int)C) : 0LL;
        u64 sx0 = 0, sx1 = 0, sq0 = 0, sq1 = 0;
        u64 chunk = (u64)blockIdx.x;
        for (long long e0 = blockIdx.x * (long long)blockDim.x; e0 < total; e0 += BN_SQ_STEPS * stride, chunk += (u64)gridDim.x) {
            if (chunk >= (u64)gridDim.x) __syncthreads();        // the last readers of the previous round are done
            int n = 0;
            #pragma unroll 1
            for (int j = 0; j < BN_SQ_STEPS; ++j) {
                const long long left = total - (e0 + j * stride);
                if (left > 0) n = j * (int)blockDim.x + (left < (long long)blockDim.x ? (int)left : (int)blockDim.x);
            }
            mask_cta_fill<RNG, 2, BN_SQ_STEPS * BN_MAX_TPB>(pool, mblk, seed_sq, chunk, n);
            #pragma unroll 1
            for (int j = 0; j < BN_SQ_STEPS; ++j) {
                const int loc = j * (int)blockDim.x + (int)threadIdx.x;
                if (loc >= n) break;
                BufStreamS<2> st{pool + loc * 2};
                const long long e = e0 + j * stride + (long long)threadIdx.x;
                const u64 x0 = (u64)x[e], x1 = (u64)x[e + total];
                u64 q0, q1;
                pini_mul1(&st, x0, x1, x0, x1, &q0, &q1);
                if (fast_cl) {
                    sx0 += x0;
                    sx1 += x1;
                    sq0 += q0;
                    sq1 += q1;
                } else {
                    long long i, m, c, f;
                    bn_decode_idx(e, D, cl, i, m, c, f);
                    atomicAdd(&sh[c], x0);
                    atomicAdd(&sh[C + c], x1);
                    atomicAdd(&sh[2 * C + c], q0);
                    atomicAdd(&sh[3 * C + c], q1);
                }
            }
        }
        if (fast_cl) {
            atomicAdd(&sh[c_fix], sx0);
            atomicAdd(&sh[C + c_fix], sx1);
            atomicAdd(&sh[2 * C + c_fix], sq0);
            atomicAdd(&sh[3 * C + c_fix], sq1);
        }
        return;
    }
    if constexpr (mask_philox_stream<RNG>::value) {
        maskedml_philox::PhiloxContStream<false> st;
        const u64 tid_g = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
        st.init(seed_sq, tid_g);
        if (cl && C <= blockDim.x && (blockDim.x % (unsigned int)C) == 0) {
            const long long c_fix = (long long)(threadIdx.x % (unsigned int)C);
            u64 sx0 = 0, sx1 = 0, sq0 = 0, sq1 = 0;
            const long long stride2 = stride << 1;
            long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x;
            for (; e + stride < total; e += stride2) {
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const long long eu = e + (long long)u * stride;
                    const long long idx0 = eu, idx1 = eu + total;
                    u64 x0 = (u64)x[idx0], x1 = (u64)x[idx1];
                    u64 q0, q1;
                    pini_mul1(&st, x0, x1, x0, x1, &q0, &q1);
                    sx0 += x0; sx1 += x1;
                    sq0 += q0; sq1 += q1;
                }
            }
            if (e < total) {
                const long long idx0 = e, idx1 = e + total;
                u64 x0 = (u64)x[idx0], x1 = (u64)x[idx1];
                u64 q0, q1;
                pini_mul1(&st, x0, x1, x0, x1, &q0, &q1);
                sx0 += x0; sx1 += x1;
                sq0 += q0; sq1 += q1;
            }
            atomicAdd(&sh[c_fix], sx0);
            atomicAdd(&sh[C + c_fix], sx1);
            atomicAdd(&sh[2 * C + c_fix], sq0);
            atomicAdd(&sh[3 * C + c_fix], sq1);
        } else {
            for (long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x;
                 e < total; e += stride) {
                long long i, m, c, f;
                bn_decode_idx(e, D, cl, i, m, c, f);
                const long long idx0 = e, idx1 = e + total;
                u64 x0 = (u64)x[idx0], x1 = (u64)x[idx1];
                u64 q0, q1;
                pini_mul1(&st, x0, x1, x0, x1, &q0, &q1);
                atomicAdd(&sh[c], x0);
                atomicAdd(&sh[C + c], x1);
                atomicAdd(&sh[2 * C + c], q0);
                atomicAdd(&sh[3 * C + c], q1);
            }
        }
    } else if (cl && C <= blockDim.x && (blockDim.x % (unsigned int)C) == 0) {
        const long long c_fix = (long long)(threadIdx.x % (unsigned int)C);
        u64 sx0 = 0, sx1 = 0, sq0 = 0, sq1 = 0;
        const long long stride2 = stride << 1;
        long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x;
        for (; e + stride < total; e += stride2) {
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const long long eu = e + (long long)u * stride;
                long long i, m, c_unused, f;
                bn_decode_idx(eu, D, true, i, m, c_unused, f);
                const long long idx0 = eu, idx1 = eu + total;
                u64 x0 = (u64)x[idx0], x1 = (u64)x[idx1];
                RNG st;
                mask_init(&st, mblk, seed_sq, (unsigned long long)(i * D.F + f), 0);
                u64 q0, q1;
                pini_mul1(&st, x0, x1, x0, x1, &q0, &q1);
                sx0 += x0;
                sx1 += x1;
                sq0 += q0;
                sq1 += q1;
            }
        }
        if (e < total) {
            long long i, m, c_unused, f;
            bn_decode_idx(e, D, true, i, m, c_unused, f);
            const long long idx0 = e, idx1 = e + total;
            u64 x0 = (u64)x[idx0], x1 = (u64)x[idx1];
            RNG st;
            mask_init(&st, mblk, seed_sq, (unsigned long long)(i * D.F + f), 0);
            u64 q0, q1;
            pini_mul1(&st, x0, x1, x0, x1, &q0, &q1);
            sx0 += x0;
            sx1 += x1;
            sq0 += q0;
            sq1 += q1;
        }
        atomicAdd(&sh[c_fix], sx0);
        atomicAdd(&sh[C + c_fix], sx1);
        atomicAdd(&sh[2 * C + c_fix], sq0);
        atomicAdd(&sh[3 * C + c_fix], sq1);
    } else {
        for (long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x;
             e < total; e += stride) {
            long long i, m, c, f;
            bn_decode_idx(e, D, cl, i, m, c, f);
            const long long idx0 = e, idx1 = e + total;
            u64 x0 = (u64)x[idx0], x1 = (u64)x[idx1];
            RNG st;
            mask_init(&st, mblk, seed_sq, (unsigned long long)(i * D.F + f), 0);
            u64 q0, q1;
            pini_mul1(&st, x0, x1, x0, x1, &q0, &q1);
            atomicAdd(&sh[c], x0);
            atomicAdd(&sh[C + c], x1);
            atomicAdd(&sh[2 * C + c], q0);
            atomicAdd(&sh[3 * C + c], q1);
        }
    }
}

template <class RNG, bool POOL>
__global__ void bn_stats_reduce_kernel(const int64_t* __restrict__ x,
                                       u64* __restrict__ acc,
                                       long long N, ShapeDiv D,
                                       u64 seed_sq, bool cl,
                                       const int64_t* __restrict__ sd,
                                       long long sbase) {
    extern __shared__ unsigned int bn_smem[];
    MaskBlock<RNG> mblk;
    if (sd) seed_sq = (u64)sd[sbase + 0];
    const long long C = D.C;
    u64* sh = (u64*)(bn_smem + mask_smem<RNG>::words);   // [4*C]: x0,x1,x2_0,x2_1
    bn_stats_reduce_core<RNG, POOL>(mblk, x, sh, N, D, seed_sq, cl);
    __syncthreads();
    for (int j = threadIdx.x; j < 4 * C; j += blockDim.x) atomicAdd(&acc[j], sh[j]);
}

template <bool NT, class RNG, bool SHORT>
__global__ void bn_stats_fin_kernel(
        u64* __restrict__ acc, long long C,
        StatsFin P,
        const int64_t* __restrict__ sd,
        long long sbase) {
    extern __shared__ unsigned int bn_smem[];
    MaskBlock<RNG> mblk;
    if (sd) P.seed_msq = (u64)sd[sbase + 1];
    u64* sh = (u64*)(bn_smem + mask_smem<RNG>::words);   // [4*C]
    bn_consume(acc, sh, 4 * C);
    bn_reset(acc, 4 * C);
    for (long long c = threadIdx.x; c < C; c += blockDim.x) {
        bn_stats_finalize_short<RNG>(mblk, c, sh, sh + 2 * C, C, P);
    }
}

template <bool NT, class RNG, bool SHORT>
__global__ void bn_stats_reduce_fin_kernel(const int64_t* __restrict__ x,
                                           u64* __restrict__ acc,
                                           unsigned int* __restrict__ done_cnt,
                                           long long N, ShapeDiv D,
                                           u64 seed_sq, bool cl,
                                           StatsFin P,
                                           const int64_t* __restrict__ sd,
                                           long long sbase) {
    extern __shared__ unsigned int bn_smem[];
    MaskBlock<RNG> mblk;
    if (sd) {
        seed_sq = (u64)sd[sbase + 0];
        P.seed_msq = (u64)sd[sbase + 1];
    }
    const long long C = D.C;
    u64* sh = (u64*)(bn_smem + mask_smem<RNG>::words);   // [4*C]
    bn_stats_reduce_core<RNG, SHORT>(mblk, x, sh, N, D, seed_sq, cl);
    if (!bn_cta_arrive_and_consume(acc, done_cnt, sh, 4 * C)) return;
    for (long long c = threadIdx.x; c < C; c += blockDim.x) {
        bn_stats_finalize_short<RNG>(mblk, c, sh, sh + 2 * C, C, P);
    }
}

template <class RNG>
__device__ __forceinline__ void bn_stats_finalize_short(
        const MaskBlock<RNG>& mblk,
        long long c, const u64* __restrict__ sum_x, const u64* __restrict__ sum_x2,
        long long C, const StatsFin& P) {
    const int ks = P.plS.p;
    int64_t* stats = P.stats;
    const u64 c_new = (u64)P.c_new, c_old = (u64)P.c_old, c_unbias = (u64)P.c_unbias;
    bn_with_channel_words(mblk, P.seed_msq, c, [&](auto* st) {
        u64 m0, m1, q0, q1, v0, v1;
        ts2_biased_st(st, sum_x[c], sum_x[C + c], P.plCnt.p, &m0, &m1);
        stats[c]     = (int64_t)m0;
        stats[C + c] = (int64_t)m1;
        u64 e0, e1;
        ts2_nonneg_st(st, sum_x2[c], sum_x2[C + c], P.plCntS.p, &e0, &e1);
        pini_mul1(st, m0, m1, m0, m1, &q0, &q1);
        ts::ts1_nonneg_st(st, q0, q1, ks, &q0, &q1);
        v0 = e0 - q0;
        v1 = e1 - q1;
        stats[2 * C + c] = (int64_t)(v0 + (u64)P.eps_i);
        stats[3 * C + c] = (int64_t)v1;
        u64 nm0, nm1, uv0, uv1, nv0, nv1;
        ts::ts1_biased_st(st, m0 * c_new, m1 * c_new, ks, &nm0, &nm1);
        ts::ts1_biased_st(st, v0 * c_unbias, v1 * c_unbias, ks, &uv0, &uv1);
        ts::ts1_biased_st(st, uv0 * c_new, uv1 * c_new, ks, &nv0, &nv1);
        const u64 rm0 = (u64)P.rm[c] * c_old, rv0 = (u64)P.rv[c] * c_old;
        if (P.secret_stats) {
            u64 pm0, pm1, pv0, pv1;
            ts::ts1_biased_st(st, rm0, (u64)P.rm[C + c] * c_old, ks, &pm0, &pm1);
            ts::ts1_biased_st(st, rv0, (u64)P.rv[C + c] * c_old, ks, &pv0, &pv1);
            nm0 += pm0;
            nm1 += pm1;
            nv0 += pv0;
            nv1 += pv1;
        } else {
            nm0 += pub_trunc_div(rm0, P.S);
            nv0 += pub_trunc_div(rv0, P.S);
        }
        P.nrm[c] = (int64_t)nm0;
        P.nrm[C + c] = (int64_t)nm1;
        P.nrv[c] = (int64_t)nv0;
        P.nrv[C + c] = (int64_t)nv1;
    });
}

template <bool SECRET_AFF, class RNG, bool SHORT>
__global__ void bn_fwd_apply_kernel(const int64_t* __restrict__ x,
                                    const int64_t* __restrict__ mu,
                                    const int64_t* __restrict__ rho,
                                    const int64_t* __restrict__ gamma,
                                    const int64_t* __restrict__ beta,
                                    int64_t* __restrict__ out,
                                    long long N, ShapeDiv D,
                                    u64 seed, u64 seed_aff, DivPlan plS, bool cl,
                                    const int64_t* __restrict__ sd,
                                    long long sbase) {
    MaskBlock<RNG> mblk;
    if (sd) {
        seed = (u64)sd[sbase + 0];
    }
    const long long total = N * D.F;
    const long long C = D.C;
    bn_apply_elements<6>(mblk, seed, total, [&](auto* st, long long e) {
        long long i, m, c, f;
        bn_decode_idx(e, D, cl, i, m, c, f);
        const long long idx0 = e, idx1 = e + total;
        u64 h0, h1, o0, o1;
        bn_mul_ts1(st, (u64)x[idx0] - (u64)mu[c], (u64)x[idx1] - (u64)mu[C + c],
                   (u64)rho[c], (u64)rho[C + c], plS.p, &h0, &h1);
        bn_mul_ts1(st, h0, h1, (u64)gamma[c], (u64)gamma[C + c], plS.p, &o0, &o1);
        out[idx0] = (int64_t)(o0 + (u64)beta[c]);
        out[idx1] = (int64_t)(o1 + (u64)beta[C + c]);
    });
}

static const int BN_RELU_TPB = 256;
template <int LANES, bool TREE, class RNG, bool SHORT>
__global__ void bn_fwd_apply_relu_wmask_packed_cl_kernel(
        const int64_t* __restrict__ x,
        const int64_t* __restrict__ mu,
        const int64_t* __restrict__ rho,
        const int64_t* __restrict__ gamma,
        const int64_t* __restrict__ beta,
        const int64_t* __restrict__ res,
        int64_t* __restrict__ out,
        int64_t* __restrict__ mask,
        long long N, long long F, long long C,
        long long words_per_row, long long S_lanes,
        FastDiv64 fd_wpr, FastDiv64 fd_C,
        int preshift,
        u64 seed_bn, u64 seed_aff, u64 seed_relu,
        DivPlan plS, bool secret_aff,
        const int64_t* __restrict__ sd, long long sbase) {
    MaskBlock<RNG> mblk;
    if (sd) {
        seed_bn = (u64)sd[sbase + 0];
    }
    const long long u = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const long long total_words = N * words_per_row;
    static_assert(TREE, "TREE must be true");
    extern __shared__ unsigned int bn_smem[];
    unsigned int* pool = bn_smem + mask_smem<RNG>::words;
    if constexpr (bn_is_heavy_cipher<RNG>::value) {
        const long long left = total_words - blockIdx.x * (long long)blockDim.x;
        const int n = left < (long long)blockDim.x ? (int)left : (int)blockDim.x;
        mask_cta_fill<RNG, 13, 2 * BN_RELU_TPB>(pool, mblk, seed_bn, (u64)blockIdx.x, 2 * n);
    }
    if (u >= total_words) return;
    long long i, rw, t, c;
    fast_divmod64(u, fd_wpr, i, rw);
    fast_divmod64(rw, fd_C, t, c);
    const long long total = N * F;
    typename bn_thread_stream<RNG>::type st;
    if constexpr (!bn_is_heavy_cipher<RNG>::value) bn_thread_stream<RNG>::init(&st, mblk, seed_bn, (u64)u);
    auto normalise = [&](auto* s, long long idx0, long long idx1, u64* y0, u64* y1) {
        u64 h0, h1, o0, o1;
        bn_mul_ts1(s, (u64)x[idx0] - (u64)mu[c], (u64)x[idx1] - (u64)mu[C + c], (u64)rho[c], (u64)rho[C + c], plS.p, &h0, &h1);
        bn_mul_ts1(s, h0, h1, (u64)gamma[c], (u64)gamma[C + c], plS.p, &o0, &o1);
        *y0 = o0 + (u64)beta[c];
        *y1 = o1 + (u64)beta[C + c];
        if (res) {
            *y0 += (u64)res[idx0];
            *y1 += (u64)res[idx1];
        }
    };
    auto select = [&](auto* s, long long idx0, long long idx1, u64 y0, u64 y1, u64 sg0, u64 sg1) {
        const u64 k0 = 1ULL - sg0, k1 = 0ULL - sg1;
        u64 r0, r1;
        pini_mul1(s, y0, y1, k0, k1, &r0, &r1);
        out[idx0]  = (int64_t)r0;
        out[idx1]  = (int64_t)r1;
        mask[idx0] = (int64_t)k0;
        mask[idx1] = (int64_t)k1;
    };
    const long long row = i * F + c;
    if constexpr (mask_hw_lowered<RNG>::value) {
        u64 y0[2], y1[2], e0[2], e1[2], s0[2], s1[2];
        #pragma unroll
        for (int L = 0; L < 2; ++L) {
            const long long idx0 = row + (t * 2 + L) * C;
            normalise(&st, idx0, idx0 + total, &y0[L], &y1[L]);
            e0[L] = (u64)((long long)(y0[L] - 1ULL) >> preshift);
            e1[L] = (u64)((long long)y1[L] >> preshift);
        }
        maskedml::pini::ltz_lanes_st<2, 32>(&st, e0, e1, s0, s1);
        #pragma unroll
        for (int L = 0; L < 2; ++L) {
            const long long idx0 = row + (t * 2 + L) * C;
            select(&st, idx0, idx0 + total, y0[L], y1[L], s0[L], s1[L]);
        }
    } else {
        auto lane = [&](auto* s, int L) {
            const long long idx0 = row + (t * 2 + L) * C, idx1 = idx0 + total;
            u64 y0, y1;
            normalise(s, idx0, idx1, &y0, &y1);
            const maskedml::pini::Share sg = maskedml::pini::ltz_st<32>(
                s, (u64)((long long)(y0 - 1ULL) >> preshift), (u64)((long long)y1 >> preshift));
            select(s, idx0, idx1, y0, y1, sg.s0, sg.s1);
        };
        if constexpr (bn_is_heavy_cipher<RNG>::value) {
            #pragma unroll 1
            for (int L = 0; L < 2; ++L) {
                BufStreamS<13> ps{pool + (2 * (int)threadIdx.x + L) * 13};
                lane(&ps, L);
            }
        } else {
            #pragma unroll
            for (int L = 0; L < 2; ++L) lane(&st, L);
        }
    }
}

static DivPlan div_plan(long long d) {
    DivPlan pl; pl.p = 0; pl.cq = 0ULL;
    if (d <= 1) return pl;
    unsigned long long u = (unsigned long long)d;
    while ((u & 1ULL) == 0ULL) { u >>= 1; ++pl.p; }
    if (u > 1ULL) {
        pl.cq = (4294967296ULL + u / 2ULL) / u;
        if (pl.cq == 0ULL) pl.cq = 1ULL;
    }
    return pl;
}

static long long reduce_blocks(long long total, int threads) {
    long long blocks = (total + threads - 1) / threads;
    long long cap = 1024;
    if (blocks > cap) blocks = cap;
    return blocks;
}

struct BnScratch {
    u64* acc;
    unsigned int* done;
};

static BnScratch bn_scratch(long long C) {
    static std::map<long long, BnScratch> accs;
    auto it = accs.find(C);
    if (it != accs.end()) return it->second;
    BnScratch s{nullptr, nullptr};
    if (cudaMalloc(&s.acc, 4 * C * sizeof(u64)) != cudaSuccess ||
        cudaMalloc(&s.done, sizeof(unsigned int)) != cudaSuccess) {
        cudaFree(s.acc);
        throw std::runtime_error("batch normalization: not enough GPU memory for the sums");
    }
    cudaMemset(s.acc, 0, 4 * C * sizeof(u64));
    cudaMemset(s.done, 0, sizeof(unsigned int));
    accs[C] = s;
    return s;
}

void bn_bwd_relu_cuda_launch(const int64_t* g_upstream,
                             const int64_t* relu_mask,
                             int64_t* g_masked,
                             const int64_t* x, const int64_t* mu,
                             const int64_t* rho, const int64_t* gamma,
                             int64_t* sum_g, int64_t* stats,
                             int64_t* gw, int64_t* out,
                             long long N, long long F, long long C,
                             long long c_mul, long long c_div, long long S,
                             const unsigned long long* seeds,
                             unsigned long long seed_rmul, bool cl,
                             const int64_t* sd, long long sbase_rmul,
                             long long sbase, bool secret_gamma,
                             cudaStream_t stream) {
    int threads = 256;
    long long total = N * F;
    if (total <= 0) return;
    size_t shmem = 4 * C * sizeof(u64);
    ShapeDiv D = shape_div(F, C);
    BwdFin P;
    P.rho = rho; P.gamma = gamma; P.stats = stats; P.gw = gw;
    P.c_mul = c_mul; P.plD = div_plan(c_div); P.plS = div_plan(S);
    P.seed_rho2 = seeds[1]; P.seed_ps = seeds[2]; P.seed_gw = seeds[5];
    P.seed_gs = secret_gamma ? seeds[6] : 0ULL;
    P.secret_gamma = secret_gamma;
    BnScratch scr = bn_scratch(C);
    unsigned int rblocks = (unsigned int)reduce_blocks(total, threads);
    unsigned int blocks = (unsigned int)((total + 2LL * threads - 1LL) / (2LL * threads));
    const bool with_relu = (relu_mask != nullptr);
    const int64_t* g_apply = with_relu ? g_masked : g_upstream;
    const long long steps = bn_reduce_steps(total, rblocks, threads, BN_DOT_STEPS);
    const int w_dot = with_relu ? bn_dot_words<true>::value : bn_dot_words<false>::value;
    #define BN_BWD_RELU_LAUNCH(RNG)                                               \
        do {                                                                      \
            const size_t tab = mask_smem<RNG>::words * sizeof(unsigned int);      \
            const size_t pool_r = bn_pool_bytes<RNG>(steps, threads, w_dot);      \
            const size_t pool_a = bn_pool_bytes<RNG>(2, threads, 6);              \
            const bool use_single = !bn_is_heavy_cipher<RNG>::value;              \
            if (use_single) {                                                     \
                if (with_relu) {                                                  \
                    bn_bwd_reduce_fin_kernel<true, RNG, true>                           \
                        <<<rblocks, threads, shmem + tab + pool_r, stream>>>(              \
                        g_upstream, relu_mask, g_masked, x, mu, scr.acc, scr.done,\
                        (u64*)sum_g, N, D, seed_rmul, seeds[0], P.plS, cl, P,     \
                        sd, sbase_rmul, sbase);                                   \
                } else {                                                          \
                    bn_bwd_reduce_fin_kernel<false, RNG, true>                          \
                        <<<rblocks, threads, shmem + tab + pool_r, stream>>>(              \
                        g_upstream, nullptr, nullptr, x, mu, scr.acc, scr.done,   \
                        (u64*)sum_g, N, D, 0ULL, seeds[0], P.plS, cl, P,          \
                        sd, 0LL, sbase);                                          \
                }                                                                 \
            } else {                                                              \
                if (with_relu) {                                                  \
                    bn_bwd_reduce_kernel<true, RNG, true>                               \
                        <<<rblocks, threads, shmem + tab + pool_r, stream>>>(              \
                        g_upstream, relu_mask, g_masked, x, mu, scr.acc,          \
                        N, D, seed_rmul, seeds[0], P.plS, cl,                     \
                        sd, sbase_rmul, sbase);                                   \
                } else {                                                          \
                    bn_bwd_reduce_kernel<false, RNG, true>                              \
                        <<<rblocks, threads, shmem + tab + pool_r, stream>>>(              \
                        g_upstream, nullptr, nullptr, x, mu, scr.acc,             \
                        N, D, 0ULL, seeds[0], P.plS, cl,                          \
                        sd, 0LL, sbase);                                          \
                }                                                                 \
                bn_bwd_fin_kernel<RNG, true><<<1, 256, shmem + tab, stream>>>(          \
                    scr.acc, (u64*)sum_g, C, P, sd, sbase);                       \
            }                                                                     \
            bn_bwd_apply_kernel<RNG, true><<<blocks, threads, tab + pool_a, stream>>>(           \
                g_apply, x, mu, stats, out, N, D, seeds[3], seeds[4], P.plS, cl,  \
                sd, sbase);                                                       \
        } while (0)
    MASKEDML_MASK_DISPATCH(BN_BWD_RELU_LAUNCH(RNGSEL));
    #undef BN_BWD_RELU_LAUNCH
}

void bn_bwd_cuda_launch(const int64_t* g, const int64_t* x, const int64_t* mu,
                        const int64_t* rho, const int64_t* gamma,
                        int64_t* sum_g, int64_t* stats,
                        int64_t* gw, int64_t* out,
                        long long N, long long F, long long C,
                        long long c_mul, long long c_div, long long S,
                        const unsigned long long* seeds, bool cl,
                        const int64_t* sd, long long sbase,
                        bool secret_gamma, cudaStream_t stream) {
    bn_bwd_relu_cuda_launch(g, nullptr, nullptr, x, mu, rho, gamma,
                            sum_g, stats, gw, out, N, F, C, c_mul, c_div, S,
                            seeds, 0ULL, cl, sd, 0LL, sbase, secret_gamma, stream);
}

void bn_stats_cuda_launch(const int64_t* x, const int64_t* rm, const int64_t* rv,
                          int64_t* stats4,
                          int64_t* nrm, int64_t* nrv,
                          long long N, long long F, long long C,
                          long long S, long long eps_i, long long c_new,
                          long long c_old, long long c_unbias,
                          const unsigned long long* seeds, bool cl,
                          const int64_t* sd, long long sbase,
                          bool secret_stats, cudaStream_t stream) {
    int threads = 256;
    long long total = N * F;
    if (total <= 0) return;
    size_t shmem = 4 * C * sizeof(u64);
    ShapeDiv D = shape_div(F, C);
    long long cnt = N * (F / C);
    StatsFin P;
    P.rm = rm; P.rv = rv; P.stats = stats4; P.nrm = nrm; P.nrv = nrv;
    P.cnt = cnt; P.plCnt = div_plan(cnt); P.plCntS = div_plan(cnt * S);
    P.plS = div_plan(S); P.S = S; P.k = 0; P.eps_i = eps_i;
    P.c_new = c_new; P.c_old = c_old; P.c_unbias = c_unbias; P.seed_msq = seeds[1];
    P.secret_stats = secret_stats;
    BnScratch scr = bn_scratch(C);
    unsigned int rblocks = (unsigned int)reduce_blocks(total, threads);
    const long long steps = bn_reduce_steps(total, rblocks, threads, BN_SQ_STEPS);
    #define BN_STATS_LAUNCH(RNG)                                                  \
        do {                                                                      \
            const size_t smem = shmem + mask_smem<RNG>::words * sizeof(unsigned int); \
            const size_t pool = bn_pool_bytes<RNG>(steps, threads, 2);            \
            if (!bn_is_heavy_cipher<RNG>::value) {                                \
                bn_stats_reduce_fin_kernel<false, RNG, true>                      \
                    <<<rblocks, threads, smem + pool, stream>>>(                  \
                    x, scr.acc, scr.done, N, D, seeds[0], cl, P, sd, sbase);      \
            } else {                                                              \
                bn_stats_reduce_kernel<RNG, true>                                 \
                    <<<rblocks, threads, smem + pool, stream>>>(                  \
                    x, scr.acc, N, D, seeds[0], cl, sd, sbase);                   \
                bn_stats_fin_kernel<false, RNG, true><<<1, 256, smem, stream>>>(  \
                    scr.acc, C, P, sd, sbase);                                    \
            }                                                                     \
        } while (0)
    MASKEDML_MASK_DISPATCH(BN_STATS_LAUNCH(RNGSEL));
    #undef BN_STATS_LAUNCH
}

void bn_fwd_apply_cuda_launch(const int64_t* x, const int64_t* mu,
                              const int64_t* rho, const int64_t* gamma,
                              const int64_t* beta, int64_t* out,
                              long long N, long long F, long long C,
                              unsigned long long seed, unsigned long long seed_aff,
                              long long S, bool cl,
                              const int64_t* sd, long long sbase, cudaStream_t stream) {
    int threads = 256;
    long long total = N * F;
    ShapeDiv D = shape_div(F, C);
    unsigned int blocks = (unsigned int)((total + 2LL * threads - 1LL) / (2LL * threads));
    const DivPlan plS = div_plan(S);
    MASKEDML_MASK_DISPATCH((
        bn_fwd_apply_kernel<true, RNGSEL, true><<<blocks, threads,
            mask_smem<RNGSEL>::words * sizeof(unsigned int) + bn_pool_bytes<RNGSEL>(2, threads, 6), stream>>>(
            x, mu, rho, gamma, beta, out, N, D, seed, seed_aff, plS, cl, sd, sbase)));
}

void bn_fwd_apply_relu_wmask_cuda_launch(
        const int64_t* x, const int64_t* mu, const int64_t* rho,
        const int64_t* gamma, const int64_t* beta, const int64_t* res,
        int64_t* out, int64_t* mask,
        long long N, long long F, long long C, long long S, int preshift,
        unsigned long long seed_bn, unsigned long long seed_aff,
        unsigned long long seed_relu,
        const int64_t* sd, long long sbase, cudaStream_t stream) {
    const long long total = N * F;
    if (total <= 0) return;
    const int threads = 256;
    const DivPlan plS = div_plan(S);
    static_assert(BN_RELU_TPB == 256, "the thread count of this launcher");
    // two 32-bit lanes per word
    const long long words_per_row = F / 2;
    const long long S_lanes = F / C / 2;
    const long long total_words = N * words_per_row;
    const unsigned int nb = (unsigned int)((total_words + threads - 1) / threads);
    const FastDiv64 fd_wpr = make_fast_div64(words_per_row);
    const FastDiv64 fd_C = make_fast_div64(C);
    MASKEDML_MASK_DISPATCH((
        bn_fwd_apply_relu_wmask_packed_cl_kernel<2, true, RNGSEL, true>
            <<<nb, threads, mask_smem<RNGSEL>::words * sizeof(unsigned int) + bn_pool_bytes<RNGSEL>(2, threads, 13),
               stream>>>(
            x, mu, rho, gamma, beta, res, out, mask, N, F, C, words_per_row,
            S_lanes, fd_wpr, fd_C, preshift, seed_bn, seed_aff, seed_relu,
            plS, true, sd, sbase)));
}

template <class RNG, bool POOL>
__global__ void encrypt_f32_kernel(const float* __restrict__ x,
                                   int64_t* __restrict__ out,
                                   long long E, float scale_f,
                                   u64 seed,
                                   const int64_t* __restrict__ sd,
                                   long long sbase) {
    MaskBlock<RNG> mblk;
    if (sd) seed = (u64)sd[sbase];
    if constexpr (!POOL) {
        long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x;
        if (e >= E) return;
        RNG st;
        mask_init(&st, mblk, seed, (unsigned long long)e, 0);
        u64 r = maskedml::pini::random_u64(&st);
        int64_t v = (int64_t)(x[e] * scale_f);
        out[e] = (int64_t)((u64)v - r);
        out[E + e] = (int64_t)r;
    } else bn_apply_elements<2>(mblk, seed, E, [&](auto* st, long long e) {
        const u64 r = maskedml::pini::random_u64(st);
        const int64_t v = (int64_t)(x[e] * scale_f);
        out[e] = (int64_t)((u64)v - r);
        out[E + e] = (int64_t)r;
    });
}

static const int BN_GAP_WARPS = 16;
template <class RNG, bool SHORT>
__global__ void gap2d_ts_kernel(const int64_t* __restrict__ x,
                                int64_t* __restrict__ out,
                                long long N, long long C, FastDiv64 fdC, long long HW,
                                int k, u64 seed, bool cl,
                                const int64_t* __restrict__ sd,
                                long long sbase) {
    MaskBlock<RNG> mblk;
    if (sd) seed = (u64)sd[sbase];
    long long wid = (blockIdx.x * (long long)blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    long long NC = N * C;
    constexpr bool POOL = SHORT && bn_is_heavy_cipher<RNG>::value;
    extern __shared__ unsigned int bn_smem[];
    unsigned int* const pool = bn_smem + mask_smem<RNG>::words;
    if constexpr (POOL) {
        const int per_block = (int)(blockDim.x >> 5);
        const long long left = NC - (long long)blockIdx.x * (long long)per_block;
        mask_cta_fill<RNG, 1, BN_GAP_WARPS>(pool, mblk, seed, (u64)blockIdx.x, left < (long long)per_block ? (int)left : per_block);
    }
    if (wid >= NC) return;
    long long i, c;
    fast_divmod64(wid, fdC, i, c);
    long long F = C * HW;
    u64 s0 = 0, s1 = 0;
    if (cl) {
        long long base0 = i * F + c;
        long long base1 = (i + N) * F + c;
        for (long long sp = lane; sp < HW; sp += 32) {
            s0 += (u64)x[base0 + sp * C];
            s1 += (u64)x[base1 + sp * C];
        }
    } else {
        long long base0 = (i * C + c) * HW;
        long long base1 = ((i + N) * C + c) * HW;
        for (long long sp = lane; sp < HW; sp += 32) {
            s0 += (u64)x[base0 + sp];
            s1 += (u64)x[base1 + sp];
        }
    }
    unsigned int mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1) {
        s0 += __shfl_down_sync(mask, s0, off);
        s1 += __shfl_down_sync(mask, s1, off);
    }
    if (lane == 0) {
        u64 o0, o1;
        if constexpr (POOL) {
            ts::ts1_biased(pool[threadIdx.x >> 5], s0, s1, k, &o0, &o1);
        } else {
            RNG st;
            mask_init(&st, mblk, seed, (unsigned long long)wid, 0);
            if constexpr (SHORT) ts::ts1_biased_st(&st, s0, s1, k, &o0, &o1);
            else                 ts::ts_biased(&st, s0, s1, k, &o0, &o1);
        }
        out[wid] = (int64_t)o0;
        out[NC + wid] = (int64_t)o1;
    }
}

void encrypt_f32_cuda_launch(const float* x, int64_t* out,
                             long long E, float scale_f,
                             unsigned long long seed,
                             const int64_t* sd, long long sbase,
                             cudaStream_t stream) {
    const int threads = 256;
    if (E <= 0) return;
    MASKEDML_MASK_DISPATCH(({
        constexpr bool heavy = bn_is_heavy_cipher<RNGSEL>::value;
        if (heavy && (E > 32768 || !bn_is_aes<RNGSEL>::value))
            encrypt_f32_kernel<RNGSEL, heavy><<<(unsigned int)((E + 2LL * threads - 1) / (2LL * threads)), threads,
                                     mask_smem<RNGSEL>::words * sizeof(unsigned int) + bn_pool_bytes<RNGSEL>(2, threads, 2),
                                     stream>>>(
                x, out, E, scale_f, seed, sd, sbase);
        else
            encrypt_f32_kernel<RNGSEL, false><<<(unsigned int)((E + threads - 1) / threads), threads,
                                     mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
                x, out, E, scale_f, seed, sd, sbase);
    }));
}

void gap2d_ts_cuda_launch(const int64_t* x, int64_t* out,
                          long long N, long long C, long long HW,
                          int k, unsigned long long seed, bool cl,
                          const int64_t* sd, long long sbase,
                          cudaStream_t stream) {
    long long NC = N * C;
    if (NC <= 0) return;
    const FastDiv64 fdC = make_fast_div64(C);
    MASKEDML_MASK_DISPATCH(({
        if (bn_is_heavy_cipher<RNGSEL>::value && NC <= (bn_is_aes<RNGSEL>::value ? 1024 : 512)) {
            gap2d_ts_kernel<RNGSEL, false><<<(unsigned int)((NC + 7) / 8), 256, mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
                x, out, N, C, fdC, HW, k, seed, cl, sd, sbase);
            return;
        }
        const int warps = bn_is_heavy_cipher<RNGSEL>::value ? BN_GAP_WARPS : 8;
        const size_t pool = bn_is_heavy_cipher<RNGSEL>::value ? BN_GAP_WARPS * sizeof(unsigned int) : 0;
        gap2d_ts_kernel<RNGSEL, true><<<(unsigned int)((NC + warps - 1) / warps), 32 * warps,
                              mask_smem<RNGSEL>::words * sizeof(unsigned int) + pool,
                              stream>>>(
            x, out, N, C, fdC, HW, k, seed, cl, sd, sbase);
    }));
}

MASKEDML_AES_ROOT_DEFINE
