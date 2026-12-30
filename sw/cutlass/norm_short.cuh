// Gadgets for normalization, inverse square root, and reciprocal
#pragma once
#include <cstdint>
#include <type_traits>
#include <cuda_runtime.h>
#include <c10/util/Exception.h>
#include "pini_binary.cuh"
#include "trunc_ts.cuh"
#include "mask_stream.cuh"

namespace norm_short {
using namespace maskedml::pini;
typedef unsigned int u32;

#define NORM_CC_UNROLL 2          // double rounds per loop iteration
struct Blk16 { u32 w[16]; };
__device__ __noinline__ Blk16 cc_block(u64 seed, u64 index, u32 ord) {
    u32 in[16];
    maskedml_chacha::chacha_state(maskedml_aes::AES_ROOT_RK, seed & ~MML_MASK_ZERO_BIT, index, ord, in);
    u32 x0 = in[0], x1 = in[1], x2 = in[2], x3 = in[3], x4 = in[4], x5 = in[5], x6 = in[6], x7 = in[7];
    u32 x8 = in[8], x9 = in[9], x10 = in[10], x11 = in[11], x12 = in[12], x13 = in[13], x14 = in[14], x15 = in[15];
#pragma unroll 1
    for (int i = 0; i < MML_CHACHA_ROUNDS / 2; i += NORM_CC_UNROLL) {
#pragma unroll
        for (int j = 0; j < NORM_CC_UNROLL; ++j) {
            MML_CHACHA_QR(x0, x4, x8,  x12); MML_CHACHA_QR(x1, x5, x9,  x13);
            MML_CHACHA_QR(x2, x6, x10, x14); MML_CHACHA_QR(x3, x7, x11, x15);
            MML_CHACHA_QR(x0, x5, x10, x15); MML_CHACHA_QR(x1, x6, x11, x12);
            MML_CHACHA_QR(x2, x7, x8,  x13); MML_CHACHA_QR(x3, x4, x9,  x14);
        }
    }
    static_assert((MML_CHACHA_ROUNDS / 2) % NORM_CC_UNROLL == 0, "whole iterations");
    const u32 x[16] = {x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15};
    const bool zero = (seed & MML_MASK_ZERO_BIT) != 0;
    Blk16 b;
#pragma unroll
    for (int k = 0; k < 16; ++k) b.w[k] = zero ? 0u : x[k] + in[k];
    return b;
}

struct CcStream { u64 seed, index; u32 ord; int have; u32 w[16]; };
__device__ __forceinline__ u32 curand(CcStream* s) {
    if (s->have == 0) {
        const Blk16 b = cc_block(s->seed, s->index, s->ord++);
#pragma unroll
        for (int k = 0; k < 16; ++k) s->w[k] = b.w[k];
        s->have = 16;
    }
    return maskedml_chacha::chacha_select(s->w, 16 - s->have--);
}
__device__ __forceinline__ u64 random_u64(CcStream* s) {
    const u32 hi = curand(s), lo = curand(s);
    return ((u64)hi << 32) | (u64)lo;
}

template <class RNG> struct is_chacha : std::false_type {};
template <int G, bool R> struct is_chacha<maskedml_chacha::ChaChaStreamG<G, R>> : std::true_type {};
// The generator that a kernel of this file uses
template <class RNG> struct stream_of { typedef RNG type; };
template <int G, bool R> struct stream_of<maskedml_chacha::ChaChaStreamG<G, R>> { typedef CcStream type; };
template <class RNG>
__device__ __forceinline__ void open(typename stream_of<RNG>::type* s, const MaskBlock<RNG>& mblk, u64 seed, u64 index, u32 base) {
    if constexpr (is_chacha<RNG>::value) { s->seed = seed; s->index = index; s->ord = base; s->have = 0; }
    else mask_init_block(s, mblk, seed, index, base);
}

// One block of the generator
template <class RNG>
__device__ __forceinline__ void block_to_smem(u32* __restrict__ s, const MaskBlock<RNG>& mblk, u64 seed, u64 index, u32 ord) {
    if constexpr (is_chacha<RNG>::value) {
        const Blk16 b = cc_block(seed, index, ord);
        uint4* d = reinterpret_cast<uint4*>(s);
#pragma unroll
        for (int k = 0; k < 4; ++k) d[k] = make_uint4(b.w[4 * k], b.w[4 * k + 1], b.w[4 * k + 2], b.w[4 * k + 3]);
    } else {
        RNG st;
        mask_init_block(&st, mblk, seed, index, ord);
#pragma unroll
        for (int j = 0; j < mask_block_words<RNG>::value; ++j) s[j] = curand(&st);
    }
}

struct TapeStream {
    u32 p;
};
template <class RNG>
__device__ __forceinline__ TapeStream tape_at(const u32* tape, int first) {
    TapeStream t;
    const u32 a = (u32)__cvta_generic_to_shared(tape);
    t.p = a + 4u * (u32)first;
    return t;
}
__device__ __forceinline__ u32 curand(TapeStream* s) {
    const u32 v = smem_ld_u32(s->p);
    s->p += 4u;
    return v;
}
__device__ __forceinline__ u64 random_u64(TapeStream* s) {
    const u32 hi = curand(s), lo = curand(s);
    return ((u64)hi << 32) | (u64)lo;
}

template <int W, int BW, bool LOG>
__device__ __forceinline__ void pool_pair(RegStream<W>* s, const u32* __restrict__ pool, long long g) {
    static_assert(W % 4 == 0 && 16 % W == 0, "vector loads");
    const uint4* q = reinterpret_cast<const uint4*>(pool + g * W);
#pragma unroll
    for (int k = 0; k < W / 4; ++k) {
        const uint4 v = q[k];
        s->w[4 * k] = v.x; s->w[4 * k + 1] = v.y; s->w[4 * k + 2] = v.z; s->w[4 * k + 3] = v.w;
    }
    s->i = 0;
}

template <class ST>
__device__ __forceinline__ void ts2_nonneg_st(ST* st, u64 x0, u64 x1, int k, u64* q0, u64* q1) {
#if MASKEDML_TRUNC_VARIANT
    const u32 w0 = curand(st), w1 = curand(st);
    ts::ts_variant_wide_dev(w0 ^ w1, x0, x1, k, q0, q1);
#else
    if constexpr (mask_hw_lowered<ST>::value) ts::ts_nonneg(st, x0, x1, k, q0, q1);
    else { const u32 w0 = curand(st), w1 = curand(st); maskedml::pshort::ts2_core((u64)x0, (u64)(0ULL - x1), k, w0, w1, q0, q1); }
#endif
}
template <class ST>
__device__ __forceinline__ void ts2_biased_st(ST* st, u64 x0, u64 x1, int k, u64* q0, u64* q1) {
    if constexpr (mask_hw_lowered<ST>::value) ts::ts_biased(st, x0, x1, k, q0, q1);
    else {
        const u64 bias = 1ULL << 62;
        const u32 w0 = curand(st), w1 = curand(st);
        maskedml::pshort::ts2_core((u64)(x0 + bias), (u64)(0ULL - x1), k, w0, w1, q0, q1);
        *q0 -= bias >> k;
    }
}
template <class ST>
__device__ __forceinline__ Share a2b64_st(ST* st, u64 x0, u64 x1) {
    if constexpr (mask_hw_lowered<ST>::value) {
        return a2b(st, x0, x1, 6, 6);
    } else {
        const u64 r0 = random_u64(st);
        const u64 r1 = random_u64(st);
        const Share a{x0 ^ r0, r0};
        const Share b{x1 ^ r1, r1};
        Share P{a.s0 ^ b.s0, a.s1 ^ b.s1};
        const Share P_init = P;
        Share S = pini_and(st, a, b);
        constexpr u64 in6[6] = {0x5555555555555555ULL, 0x2222222222222222ULL, 0x0808080808080808ULL,
                                0x0080008000800080ULL, 0x0000800000008000ULL, 0x0000000080000000ULL};
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const u64 in_mask = in6[i];
            const u64 mult = (((u64)1 << ((1 << i) + 1)) - 2);
            const u64 out_mask = in_mask * mult;
            const Share P0{P.s0 & out_mask, P.s1 & out_mask};
            const Share S1{(S.s0 & in_mask) * mult, (S.s1 & in_mask) * mult};
            const Share u0 = pini_and(st, P0, S1);
            if (i < 5) {
                const Share P1{(P.s0 & in_mask) * mult, (P.s1 & in_mask) * mult};
                const Share u1 = pini_and(st, P0, P1);
                P.s0 = (P.s0 & ~out_mask) ^ u1.s0;
                P.s1 = (P.s1 & ~out_mask) ^ u1.s1;
            }
            S.s0 ^= u0.s0;
            S.s1 ^= u0.s1;
        }
        return Share{P_init.s0 ^ (S.s0 << 1), P_init.s1 ^ (S.s1 << 1)};
    }
}

// One-hot position of the leading one of v (Boolean shares z)
template <class ST>
__device__ __forceinline__ Share lead_onehot(ST* st, u64 v0, u64 v1) {
    Share B = a2b64_st(st, v0, v1);
#pragma unroll
    for (int rr = 0; rr < 6; ++rr) {
        const int d = 1 << rr;                                   // arithmetic shift per share; a|b = a ^ b ^ (a&b)
        const Share Bs{(u64)((int64_t)B.s0 >> d), (u64)((int64_t)B.s1 >> d)};
        const Share aa = pini_and(st, B, Bs);
        B.s0 = B.s0 ^ Bs.s0 ^ aa.s0;
        B.s1 = B.s1 ^ Bs.s1 ^ aa.s1;
    }
    return Share{B.s0 ^ (u64)((int64_t)B.s0 >> 1), B.s1 ^ (u64)((int64_t)B.s1 >> 1)};
}

struct InvsqrtK { long long KC, K3, K2, K1, K0; int log2S; };

// Mantissa, polynomial, final product: words 48..61.
template <class ST>
__device__ __forceinline__ Share invsqrt_poly(ST* st, u64 v0, u64 v1, u64 rev0, u64 rev1, u64 ce0, u64 ce1, const InvsqrtK& c) {
    u64 t0, t1, w0, w1;
    pini_mul1(st, v0, v1, rev0, rev1, &t0, &t1);
    ts2_nonneg_st(st, t0, t1, 48, &w0, &w1);
    w0 -= (u64)c.KC;
    u64 q0 = w0 * (u64)c.K3 + (u64)c.K2, q1 = w1 * (u64)c.K3;
    ts::ts1_biased_st(st, q0, q1, c.log2S, &q0, &q1);
    u64 p0, p1;
    pini_mul1(st, w0, w1, q0, q1, &p0, &p1);
    ts::ts1_biased_st(st, p0, p1, c.log2S, &p0, &p1);
    p0 += (u64)c.K1;
    u64 h0, h1;
    pini_mul1(st, w0, w1, p0, p1, &h0, &h1);
    ts::ts1_biased_st(st, h0, h1, c.log2S, &h0, &h1);
    h0 += (u64)c.K0;
    u64 r0, r1;
    Share y;
    pini_mul1(st, h0, h1, ce0, ce1, &r0, &r1);
    ts::ts1_nonneg_wide_st(st, r0, r1, 16, &y.s0, &y.s1);
    return y;
}

template <class ST>
__device__ __forceinline__ Share invsqrt_scalar(ST* st, u64 v0, u64 v1, const int64_t* __restrict__ w_tab, u64 eps_sum, const InvsqrtK& c) {
    v0 += eps_sum;
    const Share z = lead_onehot(st, v0, v1);
    const u64 scr0 = __brevll(z.s0) >> 1, scr1 = __brevll(z.s1) >> 1;    // bit b -> bit 62 - b
    u64 scw0 = 0, scw1 = 0;
#pragma unroll
    for (int b = 0; b < 64; ++b) {
        const u64 w_b = (u64)w_tab[b];
        scw0 ^= ((u64)0 - ((z.s0 >> b) & 1ULL)) & w_b;
        scw1 ^= ((u64)0 - ((z.s1 >> b) & 1ULL)) & w_b;
    }
    u64 rev0, rev1, ce0, ce1;
    word_b2a(st, scr0, scr1, &rev0, &rev1);
    word_b2a(st, scw0, scw1, &ce0, &ce1);
    return invsqrt_poly(st, v0, v1, rev0, rev1, ce0, ce1, c);
}

template <class RNG> struct TapeSrc {
    typedef TapeStream S;
    const u32* tape;
    __device__ __forceinline__ void chain(S* s) const { *s = tape_at<RNG>(tape, 0); }
    __device__ __forceinline__ void conv(S* s, int lane) const { *s = tape_at<RNG>(tape, 40 + 4 * lane); }
    __device__ __forceinline__ void poly(S* s) const { *s = tape_at<RNG>(tape, 48); }
};
template <class RNG> struct InlineSrc {
    typedef typename stream_of<RNG>::type S;
    const MaskBlock<RNG>& mblk;
    u64 seed, row;
    __device__ __forceinline__ void chain(S* s) const { open<RNG>(s, mblk, seed, row, 0u); }
    __device__ __forceinline__ void conv(S* s, int lane) const {
        if constexpr (mask_is_hwfifo<RNG>::value) open<RNG>(s, mblk, seed ^ (u64)(lane + 1), row, 0u);
        else open<RNG>(s, mblk, seed, row, 256u * (u32)(lane + 1));
    }
    __device__ __forceinline__ void poly(S*) const {}
};

// One warp per row (RMSNorm, LayerNorm)
template <class SRC>
__device__ __noinline__ Share invsqrt_warp(const SRC src, u64 v0, u64 v1, const int64_t* __restrict__ wt_sh, u64 eps_sum, const InvsqrtK c) {
    const int lane = threadIdx.x & 31;
    u64 z0 = 0, z1 = 0;
    typename SRC::S st;
    if (lane == 0) {
        src.chain(&st);
        v0 += eps_sum;
        const Share z = lead_onehot(&st, v0, v1);
        z0 = z.s0; z1 = z.s1;
    }
    z0 = __shfl_sync(0xffffffffu, z0, 0);
    z1 = __shfl_sync(0xffffffffu, z1, 0);
    const u64 scr0 = __brevll(z0) >> 1, scr1 = __brevll(z1) >> 1;        // bit b -> bit 62 - b
    const u64 w_a = (u64)wt_sh[lane], w_b = (u64)wt_sh[lane + 32];
    u64 scw0 = (((u64)0 - ((z0 >> lane) & 1ULL)) & w_a) ^ (((u64)0 - ((z0 >> (lane + 32)) & 1ULL)) & w_b);
    u64 scw1 = (((u64)0 - ((z1 >> lane) & 1ULL)) & w_a) ^ (((u64)0 - ((z1 >> (lane + 32)) & 1ULL)) & w_b);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        scw0 ^= __shfl_xor_sync(0xffffffffu, scw0, off);
        scw1 ^= __shfl_xor_sync(0xffffffffu, scw1, off);
    }
    u64 b0 = 0, b1 = 0;
    if (lane < 2) {
        typename SRC::S stb;
        src.conv(&stb, lane);
        word_b2a(&stb, (lane == 0) ? scr0 : scw0, (lane == 0) ? scr1 : scw1, &b0, &b1);
    }
    const u64 ce0 = __shfl_sync(0xffffffffu, b0, 1);
    const u64 ce1 = __shfl_sync(0xffffffffu, b1, 1);
    Share y{0ULL, 0ULL};
    if (lane == 0) {
        src.poly(&st);
        y = invsqrt_poly(&st, v0, v1, b0, b1, ce0, ce1, c);
    }
    return y;
}

static const int TAPE_WORDS = 64;
template <class RNG> struct RowPool {
    static const int BW = mask_block_words<RNG>::value;
    static const int NT = TAPE_WORDS / BW;
    __host__ __device__ static __forceinline__ long long bs(long long H) { return (2 * H + BW - 1) / BW; }
    __host__ __device__ static __forceinline__ long long ba(long long H) { return (4 * H + BW - 1) / BW; }
    __host__ __device__ static __forceinline__ long long words(long long H) { return TAPE_WORDS + ba(H) * BW; }
};
// Blocks from to to - 1 of the row
template <class RNG>
__device__ __forceinline__ void row_pool_fill(u32* __restrict__ pool, const MaskBlock<RNG>& mblk, u64 row, long long H,
                                              u64 s_a2b, u64 seed_sq, u64 seed_ap, int from, int to, int first) {
    typedef RowPool<RNG> P;
    const int BS = (int)P::bs(H), BA = (int)P::ba(H);
#pragma unroll 1
    for (int b = from + (int)threadIdx.x - first; b < to; b += (int)blockDim.x - first) {
        const bool tp = b < P::NT, sq = b < P::NT + BS;
        const int k = tp ? b : sq ? b - P::NT : BA - 1 - (b - P::NT - BS);        // number of the block in its region
        const u64 seed = tp ? s_a2b : sq ? seed_sq : seed_ap;
        const u64 index = tp ? row : row * (u64)(sq ? BS : BA) + (u64)k;
        block_to_smem<RNG>(pool + (tp ? k : P::NT + k) * P::BW, mblk, seed, index, tp ? (u32)k : 0u);
    }
}
template <class RNG>
__device__ __forceinline__ int pool_first_part(long long H, int threads) {
    typedef RowPool<RNG> P;
    const int first = P::NT + (int)P::bs(H), most = P::NT + (int)P::ba(H);       // = first + BA - BS
    const int n = (first + threads - 1) / threads * threads;
    return n < most ? n : most;
}
template <class RNG>
__device__ __forceinline__ void row_tape_fill(u32* __restrict__ tape, const MaskBlock<RNG>& mblk, u64 row, u64 s_a2b) {
    if ((int)threadIdx.x < RowPool<RNG>::NT)
        block_to_smem<RNG>(tape + threadIdx.x * RowPool<RNG>::BW, mblk, s_a2b, row, threadIdx.x);
}

// One value per row (inverse square root, reciprocal)
template <class RNG, int W, int ROWS>
__device__ __forceinline__ void rows_fill(u32* __restrict__ tape, const MaskBlock<RNG>& mblk, u64 seed, u64 cta, int rows) {
    constexpr int BW = mask_block_words<RNG>::value;
    static_assert(ROWS * W % BW == 0, "whole blocks");
    const int n = (rows * W + BW - 1) / BW;
#pragma unroll 1
    for (int b = (int)threadIdx.x; b < n; b += (int)blockDim.x)
        block_to_smem<RNG>(tape + b * BW, mblk, seed, cta * (u64)(ROWS * W / BW) + (u64)b, 0u);
    __syncthreads();
}

// Where a kernel gets its random words
enum { NS_INPLACE = 0,
       NS_POOL = 1 };

template <class RNG> struct Inplace {
    static const int G = mask_block_words<RNG>::value / 2;
    typedef typename stream_of<RNG>::type S;
    const MaskBlock<RNG>& mblk;
    u64 seed, base;
    __device__ __forceinline__ void at(S* s, long long g) const { open<RNG>(s, mblk, seed, base + (u64)g, 0u); }
};
template <class RNG, int W> struct Pooled {          // W words per pair of elements
    static const int G = 2;
    typedef RegStream<W> S;
    const u32* words;
    __device__ __forceinline__ void at(S* s, long long g) const { pool_pair<W, mask_block_words<RNG>::value, is_chacha<RNG>::value>(s, words, g); }
};

__device__ __forceinline__ void load2(const int64_t* __restrict__ p, u64* a, u64* b) {
    if ((((uintptr_t)p) & 15) == 0) {
        const ulonglong2 v = *reinterpret_cast<const ulonglong2*>(p);
        *a = v.x; *b = v.y;
    } else {
        *a = (u64)p[0]; *b = (u64)p[1];
    }
}
__device__ __forceinline__ void store2(int64_t* __restrict__ p, u64 a, u64 b) {
    if ((((uintptr_t)p) & 15) == 0) {
        *reinterpret_cast<ulonglong2*>(p) = make_ulonglong2(a, b);
    } else {
        p[0] = (int64_t)a; p[1] = (int64_t)b;
    }
}
__device__ __forceinline__ void pair_load(const int64_t* __restrict__ p, long long h, long long H, u64* a, u64* b) {
    if (h + 1 < H) load2(p + h, a, b);
    else { *a = (h < H) ? (u64)p[h] : 0ULL; *b = 0ULL; }
}
__device__ __forceinline__ void pair_store(int64_t* __restrict__ p, long long h, long long H, u64 a, u64 b) {
    if (h + 1 < H) store2(p + h, a, b);
    else if (h < H) p[h] = (int64_t)a;
}

// Sum over the thread block (both shares), result on thread 0; one barrier.
template <int THREADS>
__device__ __forceinline__ void block_sum(u64 s0, u64 s1, u64 warp_red[2][THREADS / 32], u64* out0, u64* out1) {
    static_assert(THREADS >= 64 && (THREADS % 32) == 0 && (THREADS / 32) <= 32, "64 to 1024 threads");
    constexpr int NW = THREADS / 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s0 += __shfl_down_sync(0xffffffffu, s0, off);
        s1 += __shfl_down_sync(0xffffffffu, s1, off);
    }
    if (lane == 0) { warp_red[0][warp] = s0; warp_red[1][warp] = s1; }
    __syncthreads();
    if (warp == 0) {
        u64 w0 = (lane < NW) ? warp_red[0][lane] : 0ULL;
        u64 w1 = (lane < NW) ? warp_red[1][lane] : 0ULL;
#pragma unroll
        for (int off = NW >> 1; off > 0; off >>= 1) {
            w0 += __shfl_down_sync(0xffffffffu, w0, off);
            w1 += __shfl_down_sync(0xffffffffu, w1, off);
        }
        if (lane == 0) { *out0 = w0; *out1 = w1; }
    }
}

template <class RNG> struct Gen { typedef RNG type; };

static inline void check_scale(int log2S) { TORCH_CHECK(log2S >= 1 && log2S <= ts::TS1_MAX_K, "the scale must be 2 to 2^29"); }

static inline size_t optin_smem() {
    static int cached[16] = {0};
    int dev = 0, v = 48 * 1024;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
        return (size_t)v;
    }
    if (cached[dev] == 0) {
        cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        cached[dev] = v;
    }
    return (size_t)cached[dev];
}
template <class K>
static void smem_attr(K kern, size_t shmem) {
    struct Entry { const void* fn; int dev; size_t granted; };
    static Entry cache[64] = {};
    static int n_cache = 0;
    const void* key = reinterpret_cast<const void*>(kern);
    int dev = -1;
    cudaGetDevice(&dev);
    for (int i = 0; i < n_cache; ++i) {
        if (cache[i].fn == key && cache[i].dev == dev) {
            if (shmem > cache[i].granted) {
                cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem);
                cache[i].granted = shmem;
            }
            return;
        }
    }
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem);
    if (n_cache < 64) {
        cache[n_cache].fn = key;
        cache[n_cache].dev = dev;
        cache[n_cache].granted = shmem;
        ++n_cache;
    }
}

template <class RNG>
static void check_pool(long long H, size_t more) {
    TORCH_CHECK(H < (1LL << 20) && (size_t)RowPool<RNG>::words(H) * 4 + more + mask_smem<RNG>::words * 4 + 2048 <= optin_smem(),
                "a row of ", H, " elements does not fit into the shared memory of one thread block");
}
}  // namespace norm_short
