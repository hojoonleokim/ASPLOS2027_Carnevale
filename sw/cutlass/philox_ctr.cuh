// Philox4x32 in counter mode
#pragma once
#include <cstdint>
#include "aes_ctr.cuh"

namespace maskedml_philox {
typedef unsigned int u32;
typedef unsigned long long u64;

static constexpr u32 kW0 = 0x9E3779B9u;
static constexpr u32 kW1 = 0xBB67AE85u;
static constexpr u32 kM0 = 0xD2511F53u;
static constexpr u32 kM1 = 0xCD9E8D57u;
static constexpr u32 kZeroBitHi = 1u << 30;

struct Blk4 {
    u32 w[4];
};

__host__ __device__ __forceinline__ u32 philox_mulhilo32(u32 a, u32 b, u32* hi) {
#if defined(__CUDA_ARCH__)
    *hi = __umulhi(a, b);
    return a * b;
#else
    const u64 prod = (u64)a * (u64)b;
    *hi = (u32)(prod >> 32);
    return (u32)prod;
#endif
}

__host__ __device__ __forceinline__ void philox_round(
        u32& c0, u32& c1, u32& c2, u32& c3, u32 k0, u32 k1) {
    u32 hi0, hi1;
    const u32 lo0 = philox_mulhilo32(kM0, c0, &hi0);
    const u32 lo1 = philox_mulhilo32(kM1, c2, &hi1);
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
}

__host__ __device__ __forceinline__ Blk4 philox4x32_10_block(
        u32 c0, u32 c1, u32 c2, u32 c3, u32 k0, u32 k1) {
    philox_round(c0, c1, c2, c3, k0, k1); k0 += kW0; k1 += kW1;
    philox_round(c0, c1, c2, c3, k0, k1); k0 += kW0; k1 += kW1;
    philox_round(c0, c1, c2, c3, k0, k1); k0 += kW0; k1 += kW1;
    philox_round(c0, c1, c2, c3, k0, k1); k0 += kW0; k1 += kW1;
    philox_round(c0, c1, c2, c3, k0, k1); k0 += kW0; k1 += kW1;
    philox_round(c0, c1, c2, c3, k0, k1); k0 += kW0; k1 += kW1;
    philox_round(c0, c1, c2, c3, k0, k1); k0 += kW0; k1 += kW1;
    philox_round(c0, c1, c2, c3, k0, k1); k0 += kW0; k1 += kW1;
    philox_round(c0, c1, c2, c3, k0, k1); k0 += kW0; k1 += kW1;
    philox_round(c0, c1, c2, c3, k0, k1);
    Blk4 out;
    out.w[0] = c0; out.w[1] = c1; out.w[2] = c2; out.w[3] = c3;
    return out;
}

#if defined(__CUDACC__)
static __device__ __noinline__ Blk4 philox_gen_blk4_noinline(
        u32 c0, u32 c2, u32 c3, u32 k0, u32 k1) {
    return philox4x32_10_block(c0, 0u, c2, c3, k0, k1);
}
#endif

template <int N>
__host__ __device__ __forceinline__ u32 philox_select_n(
        const u32* __restrict__ w, int i) {
    u32 v = w[0];
#pragma unroll
    for (int k = 1; k < N; ++k) v = (i == k) ? w[k] : v;
    return v;
}

// Combine seeds; the bit for zero masks is kept
__host__ __device__ __forceinline__ u64 philox_mix_nonce(u64 a, u64 b) {
    const u64 zbit = (a | b) & MML_MASK_ZERO_BIT;
    return ((a ^ (b * 0x9e3779b97f4a7c15ULL)) & ~MML_MASK_ZERO_BIT) | zbit;
}

// GRAIN indices share the words of a block; RESIDENT keeps the block between calls
template <int GRAIN = 1, bool RESIDENT = false> struct PhiloxStreamG;

template <> struct PhiloxStreamG<1, false> {
    static const int kWords = 4;
    u32 key_lo, key_hi;
    u32 sub_lo, sub_hi;
    u32 ctr;
    int have;
    u32 w[4];
};

__host__ __device__ __forceinline__ void philox_stream_refill(
        PhiloxStreamG<1, false>* s) {
    const u32 zmask = (s->key_hi & kZeroBitHi) ? 0u : 0xffffffffu;
    const Blk4 b = philox4x32_10_block(
        s->ctr, 0u, s->sub_lo, s->sub_hi, s->key_lo, s->key_hi & ~kZeroBitHi);
    ++s->ctr;
    s->w[0] = b.w[0] & zmask;
    s->w[1] = b.w[1] & zmask;
    s->w[2] = b.w[2] & zmask;
    s->w[3] = b.w[3] & zmask;
    s->have = 4;
}

__host__ __device__ __forceinline__ void philox_stream_init(
        PhiloxStreamG<1, false>* s, u64 nonce, u64 index, u32 base) {
    s->key_lo = (u32)nonce;
    s->key_hi = (u32)(nonce >> 32);
    s->sub_lo = (u32)index;
    s->sub_hi = (u32)(index >> 32);
    s->ctr = base;
    philox_stream_refill(s);
}

__host__ __device__ __forceinline__ void philox_stream_init_aligned(
        PhiloxStreamG<1, false>* s, u64 nonce, u64 e0, u32 base) {
    philox_stream_init(s, nonce, e0, base);
}

__host__ __device__ __forceinline__ u32 curand(PhiloxStreamG<1, false>* s) {
    if (s->have == 0) philox_stream_refill(s);
    const int i = 4 - s->have;
    --s->have;
    return philox_select_n<4>(s->w, i);
}

__host__ __device__ __forceinline__ u64 random_u64(PhiloxStreamG<1, false>* s) {
    u32 hi, lo;
    if (s->have >= 2) {
        const int i = 4 - s->have;
        hi = philox_select_n<4>(s->w, i);
        lo = philox_select_n<4>(s->w, i + 1);
        s->have -= 2;
    } else if (s->have == 1) {
        hi = s->w[3];
        philox_stream_refill(s);
        lo = s->w[0];
        s->have = 3;
    } else {
        philox_stream_refill(s);
        hi = s->w[0];
        lo = s->w[1];
        s->have = 2;
    }
    return ((u64)hi << 32) | (u64)lo;
}

template <> struct PhiloxStreamG<2, true> {
    static const int kWords = 2;
    static const u32 kNone = 0xffffffffu;
    u32 key_lo, key_hi;
    u32 sub_lo, sub_hi;
    u32 base;
    u32 ord;
    int have;
    int off;
    u32 w[4];
};

__host__ __device__ __forceinline__ void philox_stream_init(
        PhiloxStreamG<2, true>* s, u64 nonce, u64 index, u32 base) {
    s->key_lo = (u32)nonce;
    s->key_hi = (u32)(nonce >> 32);
    const u64 sub = index >> 1;
    s->sub_lo = (u32)sub;
    s->sub_hi = (u32)(sub >> 32);
    s->off = (int)(index & 1ULL) * 2;
    s->base = base;
    s->ord = PhiloxStreamG<2, true>::kNone;
    s->have = 0;
}

__host__ __device__ __forceinline__ void philox_stream_init_aligned(
        PhiloxStreamG<2, true>* s, u64 nonce, u64 e0, u32 base) {
    s->key_lo = (u32)nonce;
    s->key_hi = (u32)(nonce >> 32);
    const u64 sub = e0 >> 1;
    s->sub_lo = (u32)sub;
    s->sub_hi = (u32)(sub >> 32);
    s->off = 0;
    s->base = base;
    s->ord = PhiloxStreamG<2, true>::kNone;
    s->have = 0;
}

__host__ __device__ __forceinline__ void philox_stream_refill(
        PhiloxStreamG<2, true>* s) {
    s->ord = (s->ord == PhiloxStreamG<2, true>::kNone) ? s->base : (s->ord + 1u);
    const u32 zmask = (s->key_hi & kZeroBitHi) ? 0u : 0xffffffffu;
    const Blk4 b = philox4x32_10_block(
        s->ord, 0u, s->sub_lo, s->sub_hi, s->key_lo, s->key_hi & ~kZeroBitHi);
    s->w[0] = b.w[0] & zmask;
    s->w[1] = b.w[1] & zmask;
    s->w[2] = b.w[2] & zmask;
    s->w[3] = b.w[3] & zmask;
    s->have = 2;
}

__host__ __device__ __forceinline__ u32 curand(PhiloxStreamG<2, true>* s) {
    if (s->have == 0) philox_stream_refill(s);
    const int i = 2 - s->have;
    --s->have;
    return philox_select_n<4>(s->w, s->off + i);
}

__host__ __device__ __forceinline__ u64 random_u64(PhiloxStreamG<2, true>* s) {
    u32 hi, lo;
    if (s->have == 2) {
        hi = philox_select_n<4>(s->w, s->off);
        lo = philox_select_n<4>(s->w, s->off + 1);
        s->have = 0;
    } else if (s->have == 0) {
        philox_stream_refill(s);
        hi = philox_select_n<4>(s->w, s->off);
        lo = philox_select_n<4>(s->w, s->off + 1);
        s->have = 0;
    } else {
        hi = philox_select_n<4>(s->w, s->off + 1);
        philox_stream_refill(s);
        lo = philox_select_n<4>(s->w, s->off);
        s->have = 1;
    }
    return ((u64)hi << 32) | (u64)lo;
}

__host__ __device__ __forceinline__ void philox_stream_next_index(
        PhiloxStreamG<2, true>* s) {
    s->off += 2;
    if (s->off == 4) {
        s->off = 0;
        if (++s->sub_lo == 0u) ++s->sub_hi;
        s->ord = PhiloxStreamG<2, true>::kNone;
        s->have = 0;
        return;
    }
    if (s->ord == s->base) {
        s->have = 2;
        return;
    }
    s->ord = PhiloxStreamG<2, true>::kNone;
    s->have = 0;
}

template <> struct PhiloxStreamG<4, true> {
    static const int kWords = 3;
    u32 key_lo, key_hi;
    u32 sub_lo, sub_hi;
    u32 base;
    u32 ctr;
    int have;
    int e_in_grp;
    u32 w[4];
};

__host__ __device__ __forceinline__ void philox_stream_refill(
        PhiloxStreamG<4, true>* s) {
    const u32 zmask = (s->key_hi & kZeroBitHi) ? 0u : 0xffffffffu;
    const Blk4 b = philox4x32_10_block(
        s->ctr, 0u, s->sub_lo, s->sub_hi, s->key_lo, s->key_hi & ~kZeroBitHi);
    ++s->ctr;
    s->w[0] = b.w[0] & zmask;
    s->w[1] = b.w[1] & zmask;
    s->w[2] = b.w[2] & zmask;
    s->w[3] = b.w[3] & zmask;
    s->have = 4;
}

__host__ __device__ __forceinline__ void philox_stream_init_aligned(
        PhiloxStreamG<4, true>* s, u64 nonce, u64 e0, u32 base) {
    s->key_lo = (u32)nonce;
    s->key_hi = (u32)(nonce >> 32);
    const u64 sub = e0 >> 2;
    s->sub_lo = (u32)sub;
    s->sub_hi = (u32)(sub >> 32);
    s->base = base * 3u;
    s->ctr = s->base;
    s->have = 0;
    s->e_in_grp = 0;
}

__host__ __device__ __forceinline__ void philox_stream_init(
        PhiloxStreamG<4, true>* s, u64 nonce, u64 index, u32 base) {
    philox_stream_init_aligned(s, nonce, index, base);
    const int e = (int)(index & 3ULL);
    if (e != 0) {
        const int t0 = 3 * e;
        s->ctr = s->base + (u32)(t0 >> 2);
        const int skip = t0 & 3;
        if (skip != 0) {
            philox_stream_refill(s);
            s->have = 4 - skip;
        }
        s->e_in_grp = e;
    }
}

__host__ __device__ __forceinline__ u32 curand(PhiloxStreamG<4, true>* s) {
    if (s->have == 0) philox_stream_refill(s);
    const int i = 4 - s->have;
    --s->have;
    return philox_select_n<4>(s->w, i);
}

__host__ __device__ __forceinline__ u64 random_u64(PhiloxStreamG<4, true>* s) {
    u32 hi, lo;
    if (s->have >= 2) {
        const int i = 4 - s->have;
        hi = philox_select_n<4>(s->w, i);
        lo = philox_select_n<4>(s->w, i + 1);
        s->have -= 2;
    } else if (s->have == 1) {
        hi = s->w[3];
        philox_stream_refill(s);
        lo = s->w[0];
        s->have = 3;
    } else {
        philox_stream_refill(s);
        hi = s->w[0];
        lo = s->w[1];
        s->have = 2;
    }
    return ((u64)hi << 32) | (u64)lo;
}

__host__ __device__ __forceinline__ void philox_stream_next_index(
        PhiloxStreamG<4, true>* s) {
    ++s->e_in_grp;
    if (s->e_in_grp == 4) {
        s->e_in_grp = 0;
        if (++s->sub_lo == 0u) ++s->sub_hi;
        s->ctr = s->base;
        s->have = 0;
    }
}

template <bool NOINLINE_REFILL = false>
struct PhiloxContStream {
    u32 k0, k1;       // bit 30 is the bit for zero masks
    u32 sub_lo, sub_hi;
    u32 ctr;
    int have;
    u32 w[4];

    __host__ __device__ __forceinline__ void init(u64 nonce, u64 idx) {
        k0 = (u32)nonce;
        k1 = (u32)(nonce >> 32);
        sub_lo = (u32)idx;
        sub_hi = (u32)(idx >> 32);
        ctr = 0u;
        have = 0;
    }

    __host__ __device__ __forceinline__ void reset_phase() {
        have = 0;
    }

    __host__ __device__ __forceinline__ void refill() {
        const u32 zmask = (k1 & kZeroBitHi) ? 0u : 0xffffffffu;
        const u32 k1_clean = k1 & ~kZeroBitHi;
        Blk4 b;
#if defined(__CUDA_ARCH__)
        if constexpr (NOINLINE_REFILL) {
            b = philox_gen_blk4_noinline(ctr, sub_lo, sub_hi, k0, k1_clean);
        } else {
            b = philox4x32_10_block(ctr, 0u, sub_lo, sub_hi, k0, k1_clean);
        }
#else
        b = philox4x32_10_block(ctr, 0u, sub_lo, sub_hi, k0, k1_clean);
#endif
        ++ctr;
        w[0] = b.w[0] & zmask;
        w[1] = b.w[1] & zmask;
        w[2] = b.w[2] & zmask;
        w[3] = b.w[3] & zmask;
        have = 4;
    }
};

template <bool NOINLINE_REFILL>
__host__ __device__ __forceinline__ u32 curand(PhiloxContStream<NOINLINE_REFILL>* s) {
    if (s->have == 0) s->refill();
    const int i = 4 - s->have;
    --s->have;
    return philox_select_n<4>(s->w, i);
}

template <bool NOINLINE_REFILL>
__host__ __device__ __forceinline__ u64 random_u64(PhiloxContStream<NOINLINE_REFILL>* s) {
    u32 hi, lo;
    if (s->have >= 2) {
        const int i = 4 - s->have;
        hi = philox_select_n<4>(s->w, i);
        lo = philox_select_n<4>(s->w, i + 1);
        s->have -= 2;
    } else if (s->have == 1) {
        hi = s->w[3];
        s->refill();
        lo = s->w[0];
        s->have = 3;
    } else {
        s->refill();
        hi = s->w[0];
        lo = s->w[1];
        s->have = 2;
    }
    return ((u64)hi << 32) | (u64)lo;
}

typedef PhiloxStreamG<1, false> PhiloxStream;

}  // namespace maskedml_philox
