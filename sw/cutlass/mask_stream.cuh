// Random words from the selected generator, or from the CSPRNG Cores
#pragma once
#if defined(MASKEDML_ENABLE_HW_LOWERING) && !defined(MASKEDML_ENABLE_HWFIFO)
#define MASKEDML_ENABLE_HWFIFO 1
#endif
#include <curand_kernel.h>
#include <type_traits>
#include "aes_ctr.cuh"
#include "chacha_ctr.cuh"
#include "philox_ctr.cuh"
#include "maskedml_knobs.h"

template <class RNG> struct MaskBlock;

template <> struct MaskBlock<maskedml_aes::AesStream> {
    __device__ __forceinline__ MaskBlock(const unsigned int* = nullptr) {
        maskedml_aes::aes_load_ttable_shared();
        __syncthreads();
    }
};

template <class T> struct mask_arg { typedef T type; };

// base separates several streams of one thread
__device__ __forceinline__ void mask_init(maskedml_aes::AesStream* st,
                                          const typename mask_arg<
                                              MaskBlock<maskedml_aes::AesStream>>::type&,
                                          unsigned long long nonce,
                                          unsigned long long index,
                                          unsigned int base) {
    maskedml_aes::aes_stream_init(st, nonce, index, base);
}

using PhiloxStream = maskedml_philox::PhiloxStream;

template <class RNG> struct mask_philox_stream : std::false_type {};
template <int G, bool R>
struct mask_philox_stream<maskedml_philox::PhiloxStreamG<G, R>> : std::true_type {};

template <int G, bool R> struct MaskBlock<maskedml_philox::PhiloxStreamG<G, R>> {
    __device__ __forceinline__ MaskBlock(const unsigned int* = nullptr) {}
};

template <int G, bool R>
__device__ __forceinline__ void mask_init(
        maskedml_philox::PhiloxStreamG<G, R>* s,
        const MaskBlock<maskedml_philox::PhiloxStreamG<G, R>>&,
        unsigned long long nonce, unsigned long long index,
        unsigned int base) {
    maskedml_philox::philox_stream_init(s, nonce, index, base);
}

// Random words per block of the generator
template <class RNG> struct mask_block_words { static const int value = 4; };
template <int G, bool R> struct mask_block_words<maskedml_philox::PhiloxStreamG<G, R>> {
    static const int value = 4;
};
template <int G, bool R> struct mask_block_words<maskedml_chacha::ChaChaStreamG<G, R>> {
    static const int value = 16;
};

#ifdef MASKEDML_ENABLE_HWFIFO
struct HwFifoStream { unsigned int tok; };

template <> struct MaskBlock<HwFifoStream> {
    __device__ __forceinline__ MaskBlock(const unsigned int* = nullptr) {}
};

__device__ __forceinline__ void mask_init(HwFifoStream* s,
                                          const MaskBlock<HwFifoStream>&,
                                          unsigned long long nonce,
                                          unsigned long long index,
                                          unsigned int base) {
    unsigned int lid;
    asm("mov.u32 %0, %%laneid;" : "=r"(lid));
    const unsigned int n32 = (unsigned int)nonce ^ (unsigned int)(nonce >> 32);
    s->tok = ((n32 ^ (unsigned int)index) ^ base) ^ lid;
}

__device__ __forceinline__ void hwfifo_pop4(HwFifoStream* s,
                                            unsigned int& w0, unsigned int& w1,
                                            unsigned int& w2, unsigned int& w3) {
    unsigned int t = s->tok;
    asm volatile(
        "mad.lo.u32 %0, %4, 0x6b8e421a, %4;\n\t"
        "mad.lo.u32 %1, %0, 0x6b8e421a, %0;\n\t"
        "mad.lo.u32 %2, %1, 0x6b8e421a, %1;\n\t"
        "mad.lo.u32 %3, %2, 0x6b8e421a, %2;\n\t"
        : "=&r"(w0), "=&r"(w1), "=&r"(w2), "=&r"(w3)
        : "r"(t)
    );
    s->tok = w3;
}

__device__ __forceinline__ unsigned int curand(HwFifoStream* s) {
    unsigned int t = s->tok;
    unsigned int r;
    asm volatile("mad.lo.u32 %0, %1, 0x6b8e421a, %1;" : "=r"(r) : "r"(t));
    s->tok = r;
    return r;
}

__device__ __forceinline__ unsigned long long random_u64(HwFifoStream* s) {
    unsigned int t = s->tok;
    unsigned int hi, lo;
    asm volatile(
        "mad.lo.u32 %0, %2, 0x6b8e421a, %2;\n\t"
        "mad.lo.u32 %1, %0, 0x6b8e421a, %0;\n\t"
        : "=&r"(hi), "=&r"(lo)
        : "r"(t)
    );
    s->tok = lo;
    return ((unsigned long long)hi << 32) | (unsigned long long)lo;
}

template <> struct mask_block_words<HwFifoStream> { static const int value = 4; };

#ifdef MASKEDML_ENABLE_HW_LOWERING

__device__ __forceinline__ void hwfifo_pop2(HwFifoStream* s,
                                            unsigned int& w0, unsigned int& w1) {
    unsigned int t = s->tok;
    asm volatile(
        "mad.lo.u32 %0, %2, 0x6b8e421a, %2;\n\t"
        "mad.lo.u32 %1, %0, 0x6b8e421a, %0;\n\t"
        : "=&r"(w0), "=&r"(w1)
        : "r"(t)
    );
    s->tok = w1;
}

__device__ __forceinline__ void hwfifo_pop3(HwFifoStream* s,
                                            unsigned int& w0, unsigned int& w1,
                                            unsigned int& w2) {
    unsigned int t = s->tok;
    asm volatile(
        "mad.lo.u32 %0, %3, 0x6b8e421a, %3;\n\t"
        "mad.lo.u32 %1, %0, 0x6b8e421a, %0;\n\t"
        "mad.lo.u32 %2, %1, 0x6b8e421a, %1;\n\t"
        : "=&r"(w0), "=&r"(w1), "=&r"(w2)
        : "r"(t)
    );
    s->tok = w2;
}

__device__ __forceinline__ void hw64_split(unsigned long long v,
                                           unsigned int& lo,
                                           unsigned int& hi) {
    asm("mov.b64 {%0, %1}, %2;" : "=r"(lo), "=r"(hi) : "l"(v));
}

__device__ __forceinline__ unsigned long long hw64_join(unsigned int lo,
                                                        unsigned int hi) {
    unsigned long long out;
    asm volatile("mov.b64 %0, {%1, %2};" : "=l"(out) : "r"(lo), "r"(hi));
    return out;
}

// MaskStep
__device__ __forceinline__ unsigned long long hw64_maskstep5(
        unsigned int a, unsigned int b, unsigned int c, unsigned int d,
        unsigned int e) {
    unsigned int t, out_hi, out_lo;
    asm volatile("mad.lo.u32 %0, %1, 0x5c3a71d3, %2;" : "=r"(t)      : "r"(a), "r"(d));
    asm volatile("mad.lo.u32 %0, %1, 0x5c3a71d5, %2;" : "=r"(out_hi) : "r"(t), "r"(b));
    asm volatile("mad.lo.u32 %0, %1, 0x5c3a71d4, %2;" : "=r"(out_lo) : "r"(c), "r"(e));
    return hw64_join(out_lo, out_hi);
}

__device__ __forceinline__ unsigned long long hw64_maskstep4(
        unsigned int a, unsigned int b, unsigned int c, unsigned int d) {
    unsigned int t, out_hi, out_lo;
    asm volatile("mad.lo.u32 %0, %1, 0x5c3a71d3, %2;" : "=r"(t)      : "r"(a), "r"(d));
    asm volatile("mad.lo.u32 %0, %1, 0x5c3a71d5, %2;" : "=r"(out_hi) : "r"(t), "r"(b));
    asm volatile("mad.lo.u32 %0, %1, 0x5c3a71d4, %2;" : "=r"(out_lo) : "r"(t), "r"(c));
    return hw64_join(out_lo, out_hi);
}

__device__ __forceinline__ unsigned long long hw64_maskand5(
        unsigned int a, unsigned int b, unsigned int c, unsigned int d,
        unsigned int e) {
    unsigned int t, out_hi, out_lo;
    asm volatile("mad.lo.u32 %0, %1, 0x5d4b82e5, %2;" : "=r"(t)      : "r"(a), "r"(d));
    asm volatile("mad.lo.u32 %0, %1, 0x5d4b82e7, %2;" : "=r"(out_hi) : "r"(t), "r"(b));
    asm volatile("mad.lo.u32 %0, %1, 0x5d4b82e6, %2;" : "=r"(out_lo) : "r"(c), "r"(e));
    return hw64_join(out_lo, out_hi);
}

__device__ __forceinline__ unsigned long long hw64_maskand4(
        unsigned int a, unsigned int b, unsigned int c, unsigned int d) {
    unsigned int t, out_hi, out_lo;
    asm volatile("mad.lo.u32 %0, %1, 0x5d4b82e5, %2;" : "=r"(t)      : "r"(a), "r"(d));
    asm volatile("mad.lo.u32 %0, %1, 0x5d4b82e7, %2;" : "=r"(out_hi) : "r"(t), "r"(b));
    asm volatile("mad.lo.u32 %0, %1, 0x5d4b82e6, %2;" : "=r"(out_lo) : "r"(t), "r"(c));
    return hw64_join(out_lo, out_hi);
}

__device__ __forceinline__ unsigned long long hw64_maskmul5(
        unsigned int a, unsigned int b, unsigned int c, unsigned int d,
        unsigned int e) {
    unsigned int t, out_hi, out_lo;
    asm volatile("mad.lo.u32 %0, %1, 0x5e5c93f7, %2;" : "=r"(t)      : "r"(a), "r"(d));
    asm volatile("mad.lo.u32 %0, %1, 0x5e5c93f9, %2;" : "=r"(out_hi) : "r"(t), "r"(b));
    asm volatile("mad.lo.u32 %0, %1, 0x5e5c93f8, %2;" : "=r"(out_lo) : "r"(c), "r"(e));
    return hw64_join(out_lo, out_hi);
}

// MaskTrunc
__device__ __forceinline__ unsigned long long hw64_masktrunc4(
        unsigned int a, unsigned int b, unsigned int c, unsigned int d) {
    unsigned int t, out_hi, out_lo;
    asm volatile("mad.lo.u32 %0, %1, 0x5f6da419, %2;" : "=r"(t)      : "r"(a), "r"(d));
    asm volatile("mad.lo.u32 %0, %1, 0x5f6da41b, %2;" : "=r"(out_hi) : "r"(t), "r"(b));
    asm volatile("mad.lo.u32 %0, %1, 0x5f6da41a, %2;" : "=r"(out_lo) : "r"(t), "r"(c));
    return hw64_join(out_lo, out_hi);
}

// B2A1
__device__ __forceinline__ unsigned long long hw64_b2a4(
        unsigned int a, unsigned int b, unsigned int c, unsigned int d) {
    unsigned int t, out_hi, out_lo;
    asm volatile("mad.lo.u32 %0, %1, 0x607eb52b, %2;" : "=r"(t)      : "r"(a), "r"(d));
    asm volatile("mad.lo.u32 %0, %1, 0x607eb52d, %2;" : "=r"(out_hi) : "r"(t), "r"(b));
    asm volatile("mad.lo.u32 %0, %1, 0x607eb52c, %2;" : "=r"(out_lo) : "r"(t), "r"(c));
    return hw64_join(out_lo, out_hi);
}
#endif
#endif

template <class RNG> struct mask_hw_lowered { static const bool value = false; };
#ifdef MASKEDML_ENABLE_HW_LOWERING
template <> struct mask_hw_lowered<HwFifoStream> { static const bool value = true; };
#endif
// True for the hardware stream in both hardware builds
template <class RNG> struct mask_is_hwfifo { static const bool value = false; };
#ifdef MASKEDML_ENABLE_HWFIFO
template <> struct mask_is_hwfifo<HwFifoStream> { static const bool value = true; };
#endif

template <int G, bool R> struct MaskBlock<maskedml_chacha::ChaChaStreamG<G, R>> {
    __device__ __forceinline__ MaskBlock(const unsigned int* = nullptr) {}
};

template <int G, bool R>
__device__ __forceinline__ void mask_init(maskedml_chacha::ChaChaStreamG<G, R>* s,
                                          const MaskBlock<maskedml_chacha::ChaChaStreamG<G, R>>&,
                                          unsigned long long nonce,
                                          unsigned long long index,
                                          unsigned int base) {
    maskedml_chacha::chacha_stream_init(s, nonce, index, base);
}

template <class RNG, int G> struct mask_group { typedef RNG type; };
template <int G, int G0, bool R0>
struct mask_group<maskedml_chacha::ChaChaStreamG<G0, R0>, G> {
    typedef maskedml_chacha::ChaChaStreamG<G, true> type;
};
template <class RNG, int G> using mask_group_t = typename mask_group<RNG, G>::type;

template <class RNG, int G> struct mask_group_gain {
    static const bool value = !std::is_same<typename mask_group<RNG, G>::type, RNG>::value;
};

template <class S, class RNG> struct mask_group_blk {
    static __device__ __forceinline__ MaskBlock<S> get(const MaskBlock<RNG>&) {
        return MaskBlock<S>();
    }
};
template <class RNG> struct mask_group_blk<RNG, RNG> {
    static __device__ __forceinline__ MaskBlock<RNG> get(const MaskBlock<RNG>& m) {
        return m;
    }
};

template <class RNG>
__device__ __forceinline__ void mask_init_aligned(RNG* st, const MaskBlock<RNG>& mblk,
                                                  unsigned long long nonce,
                                                  unsigned long long e0) {
    mask_init(st, mblk, nonce, e0, 0);
}
template <int G, bool R>
__device__ __forceinline__ void mask_init_aligned(maskedml_chacha::ChaChaStreamG<G, R>* st,
                                                  const MaskBlock<maskedml_chacha::ChaChaStreamG<G, R>>&,
                                                  unsigned long long nonce,
                                                  unsigned long long e0) {
    maskedml_chacha::chacha_stream_init_aligned(st, nonce, e0, 0);
}
template <int G, bool R>
__device__ __forceinline__ void mask_init_aligned(maskedml_philox::PhiloxStreamG<G, R>* st,
                                                  const MaskBlock<maskedml_philox::PhiloxStreamG<G, R>>&,
                                                  unsigned long long nonce,
                                                  unsigned long long e0) {
    maskedml_philox::philox_stream_init_aligned(st, nonce, e0, 0);
}

template <class RNG>
__device__ __forceinline__ void mask_next_index(RNG* st, const MaskBlock<RNG>& mblk,
                                                unsigned long long nonce,
                                                unsigned long long e_next) {
    mask_init(st, mblk, nonce, e_next, 0);
}
template <int G, bool R>
__device__ __forceinline__ void mask_next_index(maskedml_chacha::ChaChaStreamG<G, R>* st,
                                                const MaskBlock<maskedml_chacha::ChaChaStreamG<G, R>>&,
                                                unsigned long long, unsigned long long) {
    maskedml_chacha::chacha_stream_next_index(st);
}
template <int G, bool R>
__device__ __forceinline__ void mask_next_index(maskedml_philox::PhiloxStreamG<G, R>* st,
                                                const MaskBlock<maskedml_philox::PhiloxStreamG<G, R>>& mblk,
                                                unsigned long long nonce,
                                                unsigned long long e_next) {
    if constexpr (G == 1) {
        mask_init(st, mblk, nonce, e_next, 0);
    } else {
        (void)mblk; (void)nonce; (void)e_next;
        maskedml_philox::philox_stream_next_index(st);
    }
}

struct NoDrawStream {};
template <class RNG> struct mask_is_nodraw { static const bool value = false; };
template <> struct mask_is_nodraw<NoDrawStream> { static const bool value = true; };

template <> struct MaskBlock<NoDrawStream> {
    __device__ __forceinline__ MaskBlock(const unsigned int* = nullptr) {}
};
__device__ __forceinline__ void mask_init(NoDrawStream*, const MaskBlock<NoDrawStream>&,
                                          unsigned long long, unsigned long long,
                                          unsigned int) {}
template <class T = NoDrawStream>
__device__ __forceinline__ unsigned int curand(NoDrawStream*) {
    static_assert(sizeof(T) == 0, "NoDrawStream draws nothing: guard the draw with mask_is_nodraw");
    return 0u;
}
template <class T = NoDrawStream>
__device__ __forceinline__ unsigned long long random_u64(NoDrawStream*) {
    static_assert(sizeof(T) == 0, "NoDrawStream draws nothing: guard the draw with mask_is_nodraw");
    return 0ull;
}

template <int STRIDE> struct BufStreamS { const unsigned int* p; };

template <int STRIDE>
__device__ __forceinline__ unsigned int curand(BufStreamS<STRIDE>* s) { return *s->p++; }

template <int STRIDE>
__device__ __forceinline__ unsigned long long random_u64(BufStreamS<STRIDE>* s) {
    unsigned int a = *s->p++, b = *s->p++;
    return ((unsigned long long)a << 32) | (unsigned long long)b;
}

template <int STRIDE> struct MaskBlock<BufStreamS<STRIDE>> {
    const unsigned int* ks;
    __device__ __forceinline__ MaskBlock(const unsigned int* keystream = nullptr)
        : ks(keystream) {}
};

template <int STRIDE>
__device__ __forceinline__ void mask_init(BufStreamS<STRIDE>* st,
                                          const MaskBlock<BufStreamS<STRIDE>>& blk,
                                          unsigned long long /*nonce*/,
                                          unsigned long long index,
                                          unsigned int base) {
    st->p = blk.ks + index * STRIDE + base;
}

__device__ __forceinline__ unsigned int smem_ld_u32(unsigned int a) {
    unsigned int v;
    asm("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
    return v;
}

template <int W> struct RegStream { unsigned int w[W]; int i; };
template <int W> struct MaskBlock<RegStream<W>> {
    __device__ __forceinline__ MaskBlock(const unsigned int* = nullptr) {}
};
template <int W, class RNG>
__device__ __forceinline__ void mask_predraw(RegStream<W>* rs, const MaskBlock<RNG>& mblk,
                                             unsigned long long nonce,
                                             unsigned long long index, unsigned int base) {
    RNG st;
    mask_init(&st, mblk, nonce, index, base);
#pragma unroll
    for (int j = 0; j < W; ++j) rs->w[j] = curand(&st);
    rs->i = 0;
}
template <int W>
__device__ __forceinline__ unsigned int curand(RegStream<W>* s) {
    return s->w[s->i++];
}
template <int W>
__device__ __forceinline__ unsigned long long random_u64(RegStream<W>* s) {
    const unsigned int hi = curand(s);
    const unsigned int lo = curand(s);
    return ((unsigned long long)hi << 32) | (unsigned long long)lo;
}

// Shared memory that a kernel needs, in words
template <class RNG> struct mask_smem { static const int words = 0; };
template <int G, bool R> struct mask_smem<maskedml_philox::PhiloxStreamG<G, R>> {
    static const int words = 0;
};
template <> struct mask_smem<maskedml_aes::AesStream> {
    static const int words = 4 * 256;
};
template <int STRIDE> struct mask_smem<BufStreamS<STRIDE>> { static const int words = 0; };
template <int G, bool R> struct mask_smem<maskedml_chacha::ChaChaStreamG<G, R>> {
    static const int words = 0;
};
template <> struct mask_smem<NoDrawStream> { static const int words = 0; };
#ifdef MASKEDML_ENABLE_HWFIFO
template <> struct mask_smem<HwFifoStream> { static const int words = 0; };
#endif
template <class RNG>
__device__ __forceinline__ void mask_init_block(RNG* st,
                                                const typename mask_arg<MaskBlock<RNG>>::type& mblk,
                                                unsigned long long nonce,
                                                unsigned long long index,
                                                unsigned int block) {
    mask_init(st, mblk, nonce, index, block);
}

template <int W> struct mask_smem<RegStream<W>> { static const int words = 0; };

template <class RNG, int W, int MAX_ELEMS> struct mask_fill_words {
    static const int blocks = (MAX_ELEMS * W + mask_block_words<RNG>::value - 1) / mask_block_words<RNG>::value;
    static const int value = blocks * mask_block_words<RNG>::value;
};
template <class RNG, int W, int MAX_ELEMS>
__device__ __forceinline__ void mask_cta_fill(unsigned int* __restrict__ s, const MaskBlock<RNG>& mblk,
                                              unsigned long long seed, unsigned long long chunk, int n_elems) {
    constexpr int BW = mask_block_words<RNG>::value;
    constexpr int BLKS = mask_fill_words<RNG, W, MAX_ELEMS>::blocks;
    const int n = (n_elems * W + BW - 1) / BW;
    for (int b = (int)threadIdx.x; b < n; b += (int)blockDim.x) {
        RNG st;
        mask_init(&st, mblk, seed, chunk * (unsigned long long)BLKS + (unsigned long long)b, 0);
#pragma unroll
        for (int j = 0; j < BW; ++j) s[b * BW + j] = curand(&st);
    }
    __syncthreads();
}

#define MASKEDML_MASK_LAUNCH(KERNEL, RNGT, GRID, BLOCK, STREAM, ...)           \
    KERNEL<RNGT><<<(GRID), (BLOCK),                                            \
                   mask_smem<RNGT>::words * sizeof(unsigned int),              \
                   (STREAM)>>>(__VA_ARGS__)

enum MaskRngChoice {
    MASK_RNG_AES_4K, MASK_RNG_PHILOX, MASK_RNG_CHACHA20,
#ifdef MASKEDML_ENABLE_HWFIFO
    MASK_RNG_HWFIFO,
#endif
};

static inline int mask_rng_choice() {
    const char* v = MASKEDML_KNOB_STR_GET(_k_mask_rng, "MASKEDML_MASK_RNG");
    if (v == nullptr || v[0] == '\0') return MASK_RNG_AES_4K;
    struct { const char* name; int choice; } known[] = {
        {"philox",   MASK_RNG_PHILOX},
        {"chacha20", MASK_RNG_CHACHA20},
        {"aes_4k",   MASK_RNG_AES_4K},
#ifdef MASKEDML_ENABLE_HWFIFO
        {"hwfifo",   MASK_RNG_HWFIFO},
#endif
    };
    for (auto& k : known) {
        const char* a = k.name; const char* b = v;
        while (*a && *a == *b) { ++a; ++b; }
        if (*a == '\0' && *b == '\0') return k.choice;
    }
    return MASK_RNG_AES_4K;
}

#ifdef MASKEDML_ENABLE_HWFIFO
#define MASKEDML_MASK_DISPATCH(BODY)                                          \
    do {                                                                      \
        switch (mask_rng_choice()) {                                          \
        case MASK_RNG_HWFIFO: {                                               \
            typedef HwFifoStream RNGSEL; BODY; break; }                       \
        case MASK_RNG_PHILOX: {                                               \
            typedef PhiloxStream RNGSEL; BODY; break; }                       \
        case MASK_RNG_CHACHA20: {                                             \
            typedef ChaChaStream RNGSEL; BODY; break; }                       \
        default: {                                                            \
            typedef maskedml_aes::AesStream RNGSEL; BODY; break; }             \
        }                                                                     \
    } while (0)
#else
#define MASKEDML_MASK_DISPATCH(BODY)                                          \
    do {                                                                      \
        switch (mask_rng_choice()) {                                          \
        case MASK_RNG_PHILOX: {                                               \
            typedef PhiloxStream RNGSEL; BODY; break; }                       \
        case MASK_RNG_CHACHA20: {                                             \
            typedef ChaChaStream RNGSEL; BODY; break; }                       \
        default: {                                                            \
            typedef maskedml_aes::AesStream RNGSEL; BODY; break; }             \
        }                                                                     \
    } while (0)
#endif
