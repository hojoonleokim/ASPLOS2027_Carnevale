// ChaCha20 in counter mode
#pragma once
#include <cstdint>
#include "aes_ctr.cuh"   // AES_ROOT_RK, MML_MASK_ZERO_BIT, u32/u64

#define MML_CHACHA_ROUNDS 20
static_assert(MML_CHACHA_ROUNDS % 2 == 0 && MML_CHACHA_ROUNDS >= 2,
              "ChaCha rounds come in double rounds");

namespace maskedml_chacha {
typedef unsigned int u32;
typedef unsigned long long u64;

__host__ __device__ __forceinline__ u32 chacha_rotl(u32 x, int n) {
#if defined(__CUDA_ARCH__)
    return __funnelshift_l(x, x, n);
#else
    return (x << n) | (x >> (32 - n));
#endif
}

#define MML_CHACHA_QR(a, b, c, d)                                            \
    do {                                                                     \
        a += b; d ^= a; d = maskedml_chacha::chacha_rotl(d, 16);            \
        c += d; b ^= c; b = maskedml_chacha::chacha_rotl(b, 12);            \
        a += b; d ^= a; d = maskedml_chacha::chacha_rotl(d, 8);             \
        c += d; b ^= c; b = maskedml_chacha::chacha_rotl(b, 7);             \
    } while (0)

// RFC 8439 2.3
__host__ __device__ __forceinline__ void chacha_block(const u32* __restrict__ in,
                                                      u32* __restrict__ out) {
    u32 x0 = in[0], x1 = in[1], x2 = in[2], x3 = in[3];
    u32 x4 = in[4], x5 = in[5], x6 = in[6], x7 = in[7];
    u32 x8 = in[8], x9 = in[9], x10 = in[10], x11 = in[11];
    u32 x12 = in[12], x13 = in[13], x14 = in[14], x15 = in[15];
#pragma unroll
    for (int i = 0; i < MML_CHACHA_ROUNDS / 2; ++i) {
        MML_CHACHA_QR(x0, x4, x8,  x12);      // column round
        MML_CHACHA_QR(x1, x5, x9,  x13);
        MML_CHACHA_QR(x2, x6, x10, x14);
        MML_CHACHA_QR(x3, x7, x11, x15);
        MML_CHACHA_QR(x0, x5, x10, x15);      // diagonal round
        MML_CHACHA_QR(x1, x6, x11, x12);
        MML_CHACHA_QR(x2, x7, x8,  x13);
        MML_CHACHA_QR(x3, x4, x9,  x14);
    }
    out[0] = x0 + in[0];   out[1] = x1 + in[1];   out[2] = x2 + in[2];   out[3] = x3 + in[3];
    out[4] = x4 + in[4];   out[5] = x5 + in[5];   out[6] = x6 + in[6];   out[7] = x7 + in[7];
    out[8] = x8 + in[8];   out[9] = x9 + in[9];   out[10] = x10 + in[10]; out[11] = x11 + in[11];
    out[12] = x12 + in[12]; out[13] = x13 + in[13]; out[14] = x14 + in[14]; out[15] = x15 + in[15];
}

// "expand 32-byte k", little-endian words.
#define MML_CHACHA_C0 0x61707865u
#define MML_CHACHA_C1 0x3320646eu
#define MML_CHACHA_C2 0x79622d32u
#define MML_CHACHA_C3 0x6b206574u

// State for a nonce, an index, and a block number
__host__ __device__ __forceinline__ void chacha_state(const u32* __restrict__ key8,
                                                      u64 nonce, u64 index,
                                                      u32 ordinal,
                                                      u32* __restrict__ st) {
    st[0] = MML_CHACHA_C0; st[1] = MML_CHACHA_C1;
    st[2] = MML_CHACHA_C2; st[3] = MML_CHACHA_C3;
#pragma unroll
    for (int i = 0; i < 8; ++i) st[4 + i] = key8[i];
    st[12] = (u32)index;
    st[13] = (u32)((ordinal << 16) | (u32)(index >> 32));
    st[14] = (u32)nonce;
    st[15] = (u32)(nonce >> 32);
}

template <int GRAIN = 1, bool RESIDENT = false> struct ChaChaStreamG {
    static_assert(GRAIN >= 1 && GRAIN <= 16 && (16 % GRAIN) == 0,
                  "grain must divide the 16-word block");
    static const int kWords = 16 / GRAIN;      // words one index owns per block
    static const int kBuf = RESIDENT ? 16 : kWords;
    static const u32 kNone = 0xffffffffu;      // no block yet
    u64 nonce, block;        // block = index / GRAIN
    u32 base;                // number of the first block
    u32 ord;                 // number of the block in w, or kNone
    u32 w[kBuf];             // the words of this index, or the whole block
    int have;                // words of this index that are left
    int off;                 // (index % GRAIN) * kWords
    u32 zero;
};

typedef ChaChaStreamG<1> ChaChaStream;

template <int N>
__device__ __forceinline__ u32 chacha_select_n(const u32* __restrict__ w, int i) {
    u32 v = w[0];
#pragma unroll
    for (int k = 1; k < N; ++k) v = (i == k) ? w[k] : v;
    return v;
}
__device__ __forceinline__ u32 chacha_select(const u32* __restrict__ w, int i) {
    return chacha_select_n<16>(w, i);
}

template <int G, bool R>
__device__ __forceinline__ void chacha_stream_refill(ChaChaStreamG<G, R>* s) {
    typedef ChaChaStreamG<G, R> S;
    s->ord = (s->ord == S::kNone) ? s->base : s->ord + 1u;
    u32 in[16];
    chacha_state(maskedml_aes::AES_ROOT_RK, s->nonce, s->block, s->ord, in);
    if constexpr (R || G == 1) {
        chacha_block(in, s->w);
    } else {
        u32 out[16];
        chacha_block(in, out);
#pragma unroll
        for (int k = 0; k < S::kWords; ++k)
            s->w[k] = chacha_select(out, s->off + k);
    }
    s->have = S::kWords;
}

template <int G, bool R>
__device__ __forceinline__ u32 curand(ChaChaStreamG<G, R>* s) {
    typedef ChaChaStreamG<G, R> S;
    if (s->have == 0) chacha_stream_refill(s);
    const int i = S::kWords - s->have;
    --s->have;
    u32 v;
    if constexpr (R) v = chacha_select(s->w, s->off + i);
    else             v = chacha_select_n<S::kWords>(s->w, i);
    return s->zero ? 0u : v;
}

template <int G, bool R>
__device__ __forceinline__ u64 random_u64(ChaChaStreamG<G, R>* s) {
    const u32 hi = curand(s);
    const u32 lo = curand(s);
    return ((u64)hi << 32) | (u64)lo;
}

template <int G, bool R>
__device__ __forceinline__ void chacha_stream_init(ChaChaStreamG<G, R>* s, u64 nonce,
                                                   u64 index, u32 base) {
    typedef ChaChaStreamG<G, R> S;
    s->zero = (nonce & MML_MASK_ZERO_BIT) ? 1u : 0u;
    s->nonce = nonce & ~MML_MASK_ZERO_BIT;
    s->block = index / G;
    s->off = (int)(index % G) * S::kWords;
    s->base = base;
    s->ord = S::kNone;
    s->have = 0;
}

template <int G, bool R>
__device__ __forceinline__ void chacha_stream_init_aligned(ChaChaStreamG<G, R>* s,
                                                           u64 nonce, u64 index,
                                                           u32 base) {
    typedef ChaChaStreamG<G, R> S;
    s->zero = (nonce & MML_MASK_ZERO_BIT) ? 1u : 0u;
    s->nonce = nonce & ~MML_MASK_ZERO_BIT;
    s->block = index / G;
    s->off = 0;                      // index % G == 0
    s->base = base;
    s->ord = S::kNone;
    s->have = 0;
}

template <int G, bool R>
__device__ __forceinline__ void chacha_stream_next_index(ChaChaStreamG<G, R>* s) {
    typedef ChaChaStreamG<G, R> S;
    s->off += S::kWords;
    if (s->off == 16) {              // last window of this block: next block
        s->off = 0;
        ++s->block;
        s->ord = S::kNone;
        s->have = 0;
        return;
    }
    if constexpr (R) {
        if (s->ord == s->base) { s->have = S::kWords; return; }
    }
    s->ord = S::kNone;
    s->have = 0;
}

}  // namespace maskedml_chacha

using maskedml_chacha::ChaChaStream;
