// LayerNorm
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdint>
#include "trunc_ts.cuh"
#include "aes_root.cuh"
#include "mask_stream.cuh"
#include "norm_short.cuh"

using namespace maskedml::pini;
namespace ns = norm_short;
typedef unsigned int u32;

namespace ln_nt_opt {
static const long long LN_NT_XSMEM_MAX_H = 768;

template <class RNG>
__device__ __forceinline__ void ln_nt_square_single(
        const MaskBlock<RNG>& mblk, const int64_t* __restrict__ x, const u64* __restrict__ x0_sh, const u64* __restrict__ x1_sh,
        long long i, long long P, long long H, u64 mean0, u64 mean1, u64 seed_sq, u64* ss0, u64* ss1) {
    const bool use_sh = (x0_sh != nullptr);
    for (long long h = threadIdx.x; h < H; h += blockDim.x) {
        const u64 d0 = (use_sh ? x0_sh[h] : (u64)x[i * H + h]) - mean0;
        const u64 d1 = (use_sh ? x1_sh[h] : (u64)x[(i + P) * H + h]) - mean1;
        RNG st;
        mask_init(&st, mblk, seed_sq, (u64)(i * H + h), 0);
        u64 c0, c1;
        pini_mul1(&st, d0, d1, d0, d1, &c0, &c1);
        *ss0 += c0; *ss1 += c1;
    }
}

__device__ __forceinline__ void ln_nt_pair(const u64* __restrict__ sh, const int64_t* __restrict__ p, long long h, long long H,
                                           u64 mean, u64* a, u64* b) {
    if (sh != nullptr) {
        const ulonglong2 v = *reinterpret_cast<const ulonglong2*>(sh + (h < H ? h : 0));
        *a = v.x; *b = v.y;
    } else {
        ns::pair_load(p, h, H, a, b);
    }
    *a = *a - mean;
    *b = *b - mean;
}

template <class SRC>
__device__ __forceinline__ void ln_nt_square(
        const SRC& src, const int64_t* __restrict__ p0, const int64_t* __restrict__ p1,
        const u64* __restrict__ x0_sh, const u64* __restrict__ x1_sh, long long H, u64 mean0, u64 mean1, u64* ss0, u64* ss1) {
    for (long long g = threadIdx.x; g * SRC::G < H; g += blockDim.x) {
        typename SRC::S st;
        src.at(&st, g);
#pragma unroll
        for (int j = 0; j < SRC::G; j += 2) {
            const long long h = g * SRC::G + j;
            u64 da0, db0, da1, db1, c0, c1;
            ln_nt_pair(x0_sh, p0, h, H, mean0, &da0, &db0);
            ln_nt_pair(x1_sh, p1, h, H, mean1, &da1, &db1);
            pini_mul1(&st, da0, da1, da0, da1, &c0, &c1);
            if (h < H) { *ss0 += c0; *ss1 += c1; }
            pini_mul1(&st, db0, db1, db0, db1, &c0, &c1);
            if (h + 1 < H) { *ss0 += c0; *ss1 += c1; }
        }
    }
}

template <class ST>
__device__ __forceinline__ void ln_nt_apply_one(
        ST* st, u64 d0, u64 d1, u64 rs0, u64 rs1, u64 wv, u64 bv, int log2S, u64* o0, u64* o1) {
    u64 c0, c1, ta0, ta1;
    pini_mul1(st, d0, d1, rs0, rs1, &c0, &c1);
    ts::ts1_biased_st(st, c0, c1, log2S, &ta0, &ta1);
    ts::ts1_biased_st(st, ta0 * wv, ta1 * wv, log2S, o0, o1);
    *o0 += bv;
}

template <class RNG>
__device__ __forceinline__ void ln_nt_apply_single(
        const MaskBlock<RNG>& mblk, const int64_t* __restrict__ x, const u64* __restrict__ x0_sh, const u64* __restrict__ x1_sh,
        const int64_t* __restrict__ gamma, const int64_t* __restrict__ beta, int64_t* __restrict__ out,
        long long i, long long P, long long H,
        u64 mean0, u64 mean1, u64 rs0, u64 rs1, u64 seed_ap, int log2S) {
    const bool use_sh = (x0_sh != nullptr);
    for (long long h = threadIdx.x; h < H; h += blockDim.x) {
        const u64 d0 = (use_sh ? x0_sh[h] : (u64)x[i * H + h]) - mean0;
        const u64 d1 = (use_sh ? x1_sh[h] : (u64)x[(i + P) * H + h]) - mean1;
        RNG st;
        mask_init(&st, mblk, seed_ap, (u64)(i * H + h), 0);
        u64 o0, o1;
        ln_nt_apply_one(&st, d0, d1, rs0, rs1, (u64)gamma[h], (u64)beta[h], log2S, &o0, &o1);
        out[i * H + h] = (int64_t)o0;
        out[(i + P) * H + h] = (int64_t)o1;
    }
}

template <class SRC>
__device__ __forceinline__ void ln_nt_apply(
        const SRC& src, const int64_t* __restrict__ p0, const int64_t* __restrict__ p1,
        const u64* __restrict__ x0_sh, const u64* __restrict__ x1_sh, const int64_t* __restrict__ gamma, const int64_t* __restrict__ beta,
        int64_t* __restrict__ out0, int64_t* __restrict__ out1, long long H, u64 mean0, u64 mean1, u64 rs0, u64 rs1, int log2S) {
    for (long long g = threadIdx.x; g * SRC::G < H; g += blockDim.x) {
        typename SRC::S st;
        src.at(&st, g);
#pragma unroll
        for (int j = 0; j < SRC::G; j += 2) {
            const long long h = g * SRC::G + j;
            const bool in_a = h < H, in_b = h + 1 < H;
            u64 da0, db0, da1, db1, oa0, oa1, ob0, ob1;
            ln_nt_pair(x0_sh, p0, h, H, mean0, &da0, &db0);
            ln_nt_pair(x1_sh, p1, h, H, mean1, &da1, &db1);
            ln_nt_apply_one(&st, da0, da1, rs0, rs1, in_a ? (u64)gamma[h] : 0ULL, in_a ? (u64)beta[h] : 0ULL, log2S, &oa0, &oa1);
            ln_nt_apply_one(&st, db0, db1, rs0, rs1, in_b ? (u64)gamma[h + 1] : 0ULL, in_b ? (u64)beta[h + 1] : 0ULL, log2S, &ob0, &ob1);
            ns::pair_store(out0, h, H, oa0, ob0);
            ns::pair_store(out1, h, H, oa1, ob1);
        }
    }
}

}  // namespace ln_nt_opt

template <int THREADS, bool EMIT, class RNG, int MODE>
__global__ void __launch_bounds__(THREADS) layernorm_nt_kernel(
        const int64_t* __restrict__ x, const int64_t* __restrict__ gamma, const int64_t* __restrict__ beta,
        const int64_t* __restrict__ w_tab, int64_t* __restrict__ out, const int64_t* __restrict__ rmask, int8_t* __restrict__ limbs,
        long long P, long long H, long long c_H, long long eps_sum,
        long long KC, long long K3, long long K2, long long K1, long long K0, int log2S,
        unsigned long long seed_sq, unsigned long long s_a2b, unsigned long long s_sor, unsigned long long s_brev,
        unsigned long long s_bce, unsigned long long s_sep, unsigned long long s_a48, unsigned long long s_b48,
        unsigned long long s_poly1, unsigned long long s_poly2, unsigned long long s_fin, unsigned long long s_a16,
        unsigned long long s_b16, unsigned long long seed_ap, const int64_t* __restrict__ device_seeds, long long seed_offset) {
    MaskBlock<RNG> mblk;
    if (device_seeds != nullptr) {
        seed_sq = (u64)device_seeds[seed_offset];
        s_a2b = (u64)device_seeds[seed_offset + 1];
        seed_ap = (u64)device_seeds[seed_offset + 13];
    }
    (void)s_sor; (void)s_brev; (void)s_bce; (void)s_sep; (void)s_a48; (void)s_b48; (void)s_poly1; (void)s_poly2; (void)s_fin;
    (void)s_a16; (void)s_b16;
    const long long i = blockIdx.x;                  // token
    const int tid = threadIdx.x;
    const ns::InvsqrtK kc{KC, K3, K2, K1, K0, log2S};
    constexpr bool HWF = mask_is_hwfifo<RNG>::value;
    typedef ns::RowPool<RNG> RP;

    __shared__ int64_t wt_sh[64];
    if (tid < 64) wt_sh[tid] = w_tab[tid];
    __shared__ u64 warp_red[2][THREADS / 32];
    __shared__ u64 mean_sh[2];
    __shared__ __align__(16) u32 tape_w[ns::TAPE_WORDS];

    extern __shared__ __align__(16) unsigned int ln_dyn_smem[];
    u32* const pool = ln_dyn_smem + mask_smem<RNG>::words;
    const bool use_x_smem = (H > 0 && H <= ln_nt_opt::LN_NT_XSMEM_MAX_H);
    u64* const x0_sh = use_x_smem ? reinterpret_cast<u64*>(pool + (MODE == ns::NS_POOL ? RP::words(H) : 0LL)) : nullptr;
    u64* const x1_sh = use_x_smem ? (x0_sh + ((H + 1) & ~1LL)) : nullptr;
    const int64_t* p0 = x + i * H;
    const int64_t* p1 = p0 + P * H;

    u64 a0 = 0, a1 = 0;
    for (long long h = tid; h < H; h += blockDim.x) {
        const u64 v0 = (u64)p0[h];
        const u64 v1 = (u64)p1[h];
        if (use_x_smem) { x0_sh[h] = v0; x1_sh[h] = v1; }
        a0 += v0;
        a1 += v1;
    }
    if (use_x_smem && (H & 1) && tid == 0) { x0_sh[H] = 0; x1_sh[H] = 0; }      // the pair behind an odd row reads as 0
    const int n_all = RP::NT + (int)RP::bs(H) + (int)RP::ba(H);
    const int n_now = ns::pool_first_part<RNG>(H, THREADS);
    if constexpr (MODE == ns::NS_POOL)
        ns::row_pool_fill<RNG>(pool, mblk, (u64)i, H, s_a2b, seed_sq, seed_ap, 0, n_now, 0);
    else if constexpr (MODE == ns::NS_INPLACE && !HWF)
        ns::row_tape_fill<RNG>(tape_w, mblk, (u64)i, s_a2b);
    const u32* const tape = (MODE == ns::NS_POOL) ? pool : tape_w;
    u64 msum0 = 0, msum1 = 0;
    ns::block_sum<THREADS>(a0, a1, warp_red, &msum0, &msum1);
    if (tid == 0) {
        u64 m0, m1;
        if constexpr (HWF) {
            typename ns::stream_of<RNG>::type stm;
            ns::open<RNG>(&stm, mblk, seed_sq ^ ts::TS_SEED_DOMAIN, (u64)i, 0u);
            ns::ts2_biased_st(&stm, msum0 * (u64)c_H, msum1 * (u64)c_H, 32, &m0, &m1);
        } else {
            ns::TapeStream stm = ns::tape_at<RNG>(tape, 62);
            ns::ts2_biased_st(&stm, msum0 * (u64)c_H, msum1 * (u64)c_H, 32, &m0, &m1);
        }
        mean_sh[0] = m0; mean_sh[1] = m1;
    }
    __syncthreads();
    const u64 mean0 = mean_sh[0], mean1 = mean_sh[1];

    u64 ss0 = 0, ss1 = 0;
    if constexpr (HWF) {
        ln_nt_opt::ln_nt_square_single<RNG>(mblk, x, x0_sh, x1_sh, i, P, H, mean0, mean1, seed_sq, &ss0, &ss1);
    } else if constexpr (MODE == ns::NS_POOL) {
        ln_nt_opt::ln_nt_square(ns::Pooled<RNG, 4>{pool + RP::NT * RP::BW}, p0, p1, x0_sh, x1_sh, H, mean0, mean1, &ss0, &ss1);
    } else {
        constexpr int G = ns::Inplace<RNG>::G;
        ln_nt_opt::ln_nt_square(ns::Inplace<RNG>{mblk, seed_sq, (u64)(i * ((H + G - 1) / G))}, p0, p1, x0_sh, x1_sh, H, mean0, mean1,
                                &ss0, &ss1);
    }

    u64 vsum0 = 0, vsum1 = 0;
    ns::block_sum<THREADS>(ss0, ss1, warp_red, &vsum0, &vsum1);

    __shared__ u64 rs_sh[2];
    if (tid < 32) {
        Share res;
        if constexpr (HWF)
            res = ns::invsqrt_warp(ns::InlineSrc<RNG>{mblk, s_a2b, (u64)i}, vsum0, vsum1, wt_sh, (u64)eps_sum, kc);
        else
            res = ns::invsqrt_warp(ns::TapeSrc<RNG>{tape}, vsum0, vsum1, wt_sh, (u64)eps_sum, kc);
        if (tid == 0) { rs_sh[0] = res.s0; rs_sh[1] = res.s1; }
    } else if constexpr (MODE == ns::NS_POOL) {
        ns::row_pool_fill<RNG>(pool, mblk, (u64)i, H, s_a2b, seed_sq, seed_ap, n_now, n_all, 32);
    }
    __syncthreads();
    const u64 rs0 = rs_sh[0], rs1 = rs_sh[1];

    int64_t* o0 = out + i * H;
    int64_t* o1 = o0 + P * H;
    if constexpr (HWF) {
        ln_nt_opt::ln_nt_apply_single<RNG>(mblk, x, x0_sh, x1_sh, gamma, beta, out, i, P, H, mean0, mean1, rs0, rs1,
                                                 seed_ap, log2S);
    } else if constexpr (MODE == ns::NS_POOL) {
        ln_nt_opt::ln_nt_apply(ns::Pooled<RNG, 8>{pool + RP::NT * RP::BW}, p0, p1, x0_sh, x1_sh, gamma, beta, o0, o1, H,
                                            mean0, mean1, rs0, rs1, log2S);
    } else {
        constexpr int G = ns::Inplace<RNG>::G;
        ln_nt_opt::ln_nt_apply(ns::Inplace<RNG>{mblk, seed_ap, (u64)(i * ((H + G - 1) / G))}, p0, p1, x0_sh, x1_sh, gamma,
                                           beta, o0, o1, H, mean0, mean1, rs0, rs1, log2S);
    }
}

void layernorm_nt_cuda_launch(const int64_t* x, const int64_t* gamma,
                              const int64_t* beta, const int64_t* w_tab,
                              int64_t* out,
                              long long P, long long H, long long eps_sum,
                              long long KC, long long K3, long long K2,
                              long long K1, long long K0, int log2S,
                              const unsigned long long* seeds,
                              const int64_t* device_seeds, long long seed_offset,
                              cudaStream_t stream) {
    unsigned int blocks = (unsigned int)P;
    if (blocks == 0) return;
    long long c_H = (long long)(((1ULL << 32) + (unsigned long long)H / 2ULL)
                                / (unsigned long long)H);

    const size_t x_smem_bytes =
        (H > 0 && H <= ln_nt_opt::LN_NT_XSMEM_MAX_H)
            ? (size_t)((H + 1) & ~1LL) * 2ULL * sizeof(unsigned long long)
            : 0ULL;
    ns::check_scale(log2S);
    #define LN_NT_GO(TPB, RNGT, MODE, POOL_BYTES) \
        [&]() { \
            const size_t sh_ = mask_smem<RNGT>::words * sizeof(unsigned int) + (POOL_BYTES) + x_smem_bytes; \
            if (sh_ > 40 * 1024) \
                ns::smem_attr(layernorm_nt_kernel<TPB, false, RNGT, MODE>, sh_); \
            layernorm_nt_kernel<TPB, false, RNGT, MODE><<<blocks, TPB, sh_, stream>>>( \
                x, gamma, beta, w_tab, out, nullptr, nullptr, P, H, c_H, eps_sum, \
                KC, K3, K2, K1, K0, log2S, \
                seeds[0], seeds[1], seeds[2], seeds[3], seeds[4], seeds[5], seeds[6], \
                seeds[7], seeds[8], seeds[9], seeds[10], seeds[11], seeds[12], \
                seeds[13], device_seeds, seed_offset); \
        }()
    #define LN_NT_LAUNCH(TPB, RNGT) \
        [&](auto gen_) { \
            typedef typename decltype(gen_)::type G_; \
            if constexpr (ns::is_chacha<G_>::value) { \
                ns::check_pool<G_>(H, x_smem_bytes); \
                LN_NT_GO(TPB, G_, ns::NS_POOL, (size_t)ns::RowPool<G_>::words(H) * 4); \
            } else { \
                LN_NT_GO(TPB, G_, ns::NS_INPLACE, 0); \
            } \
        }(ns::Gen<RNGT>{})
    if (blocks == 1 && H >= 512) { MASKEDML_MASK_DISPATCH(LN_NT_LAUNCH(512, RNGSEL)); }
    else { MASKEDML_MASK_DISPATCH(LN_NT_LAUNCH(128, RNGSEL)); }
    #undef LN_NT_LAUNCH
    #undef LN_NT_GO
}

MASKEDML_AES_ROOT_DEFINE
