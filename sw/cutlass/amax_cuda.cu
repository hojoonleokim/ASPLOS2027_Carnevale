// Masked maximum of each row, by pairwise comparisons (softmax)
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdint>
#include <cstdlib>
#include <unordered_map>
#include "maskedml_knobs.h"
#include "pini_ltz.cuh"
#include "aes_root.cuh"
#include "mask_stream.cuh"

namespace pg = maskedml::pini;
using Share = pg::Share;
using pg::TREE_PLAIN;
using pg::TREE_PACK;

typedef unsigned long long u64;

struct AmaxSeeds { unsigned long long s[26]; };

namespace amax_cc {
struct Blk16 { unsigned int w[16]; };

__device__ __noinline__ Blk16 gen_block(u64 nonce, u64 block, unsigned int ord) {
    unsigned int in[16];
    maskedml_chacha::chacha_state(maskedml_aes::AES_ROOT_RK, nonce, block, ord, in);
    Blk16 out;
    maskedml_chacha::chacha_block(in, out.w);
    return out;
}

struct Stream {
    u64 nonce;
    u64 block;
    unsigned int ord;
    unsigned int zero;
    int have;
    unsigned int w[16];
};

__device__ __forceinline__ void init(Stream* s, u64 nonce, u64 idx) {
    s->zero = (nonce & MML_MASK_ZERO_BIT) ? 1u : 0u;
    s->nonce = nonce & ~MML_MASK_ZERO_BIT;
    s->block = idx;
    s->ord = 0u;
    s->have = 0;
}

__device__ __forceinline__ unsigned int curand(Stream* s) {
    if (s->have == 0) {
        const Blk16 blk = gen_block(s->nonce, s->block, s->ord);
        ++s->ord;
        #pragma unroll
        for (int k = 0; k < 16; ++k) s->w[k] = blk.w[k];
        s->have = 16;
    }
    const int idx = 16 - s->have;
    --s->have;
    const unsigned int v = maskedml_chacha::chacha_select(s->w, idx);
    return s->zero ? 0u : v;
}

__device__ __forceinline__ u64 random_u64(Stream* s) {
    const unsigned int hi = curand(s);
    const unsigned int lo = curand(s);
    return ((u64)hi << 32) | (u64)lo;
}
}  // namespace amax_cc

__device__ __forceinline__ u64 amax_chacha_mix_nonce(u64 seed_a, u64 seed_b) {
    const u64 zbit = seed_a & MML_MASK_ZERO_BIT;
    return ((seed_a ^ (seed_b * 0x9e3779b97f4a7c15ULL)) & ~MML_MASK_ZERO_BIT) | zbit;
}

template <class RNG, bool PHILOX_NOINLINE = false>
using amax_cont_stream_t = typename std::conditional<
    mask_group_gain<RNG, 8>::value,
    amax_cc::Stream,
    typename std::conditional<
        mask_philox_stream<RNG>::value,
        maskedml_philox::PhiloxContStream<PHILOX_NOINLINE>,
        int>::type>::type;

template <int LANES, bool NOINLINE_REFILL>
__device__ __forceinline__ void amax_round_word_philox(
        maskedml_philox::PhiloxContStream<NOINLINE_REFILL>* st,
        u64* row_c0, int row_stride,
        int half, int pair_lim, int wcol,
        int nbits, int rounds, int preshift) {
    u64* row_c1 = row_c0 + row_stride;
    const int base = wcol * LANES;
    const u64 lane_mask = nbits == 64 ? ~0ULL : (((u64)1 << nbits) - 1);
    u64 p0 = 0, p1 = 0;
    #pragma unroll
    for (int lane = 0; lane < LANES; ++lane) {
        const int f = base + lane;
        u64 d0 = 0, d1 = 0;
        if (f < pair_lim) {
            d0 = row_c0[f] - row_c0[f + half];
            d1 = row_c1[f] - row_c1[f + half];
        }
        const u64 e0 = (u64)((long long)d0 >> preshift);
        const u64 e1 = (u64)((long long)d1 >> preshift);
        p0 |= (e0 & lane_mask) << (nbits * lane);
        p1 |= (e1 & lane_mask) << (nbits * lane);
    }
    constexpr int EXP_NBITS = 64 / LANES;
    constexpr int EXP_LOG = (EXP_NBITS == 32) ? 5 : (EXP_NBITS == 16) ? 4 : 3;
    if (nbits == EXP_NBITS) {
        u64 ps0, ps1;
        const Share G = pg::msb_tree_philox_fixed<EXP_LOG>(st, p0, p1, &ps0, &ps1);
        const u64 rw = (u64)curand(st);
        st->reset_phase();
        constexpr int HBITS = EXP_NBITS >> 1;
        #pragma unroll 1
        for (int lane = 0; lane < LANES; ++lane) {
            const u64 rr = maskedml_philox::random_u64(st);
            const u64 s0 = ((G.s0 >> (lane * HBITS)) ^
                            (ps0 >> (EXP_NBITS * lane + EXP_NBITS - 1))) & 1ULL;
            const u64 s1 = ((G.s1 >> (lane * HBITS)) ^
                            (ps1 >> (EXP_NBITS * lane + EXP_NBITS - 1))) & 1ULL;
            const Share m = pg::b2a_lane_fast(
                (rw >> lane) & 1ULL, (rw >> (8 + lane)) & 1ULL, rr, s0, s1);
            const int f = base + lane;
            if (f < pair_lim) {
                const u64 d0 = row_c0[f] - row_c0[f + half];
                const u64 d1 = row_c1[f] - row_c1[f + half];
                u64 o0, o1;
                pg::pini_mul1(st, m.s0, m.s1, (u64)0 - d0, (u64)0 - d1, &o0, &o1);
                row_c0[f] += o0;
                row_c1[f] += o1;
            } else {
                st->reset_phase();
            }
        }
    } else {
        st->reset_phase();
        maskedml_philox::PhiloxContStream<true> fb;
        fb.k0 = st->k0; fb.k1 = st->k1; fb.sub_lo = st->sub_lo; fb.sub_hi = st->sub_hi; fb.ctr = st->ctr; fb.have = 0;
        const int log_bits = pg::log_bits_for_nbits(nbits);
        u64 ps0, ps1;
        const Share G = pg::msb_tree<true>(
            &fb, p0, p1, pg::TREE_PACK[log_bits - 3], &ps0, &ps1);
        const u64 rw = (u64)curand(&fb);
        const int hbits = nbits >> 1;
        #pragma unroll 1
        for (int lane = 0; lane < LANES; ++lane) {
            const u64 rr = maskedml_philox::random_u64(&fb);
            const u64 s0 = ((G.s0 >> (lane * hbits)) ^
                            (ps0 >> (nbits * lane + nbits - 1))) & 1ULL;
            const u64 s1 = ((G.s1 >> (lane * hbits)) ^
                            (ps1 >> (nbits * lane + nbits - 1))) & 1ULL;
            const Share m = pg::b2a_lane_fast(
                (rw >> lane) & 1ULL, (rw >> (8 + lane)) & 1ULL, rr, s0, s1);
            const int f = base + lane;
            if (f < pair_lim) {
                const u64 d0 = row_c0[f] - row_c0[f + half];
                const u64 d1 = row_c1[f] - row_c1[f + half];
                u64 o0, o1;
                pg::pini_mul1(&fb, m.s0, m.s1, (u64)0 - d0, (u64)0 - d1, &o0, &o1);
                row_c0[f] += o0;
                row_c1[f] += o1;
            }
        }
        st->ctr = fb.ctr;
    }
}

template <int LANES>
__device__ __forceinline__ void amax_round_word_chacha(
        amax_cc::Stream* st,
        u64* row_c0, int row_stride,
        int half, int pair_lim, int wcol,
        int nbits, int rounds, int preshift) {
    u64* row_c1 = row_c0 + row_stride;
    const int base = wcol * LANES;
    const u64 lane_mask = nbits == 64 ? ~0ULL : (((u64)1 << nbits) - 1);
    u64 p0 = 0, p1 = 0;
    #pragma unroll
    for (int lane = 0; lane < LANES; ++lane) {
        const int f = base + lane;
        u64 d0 = 0, d1 = 0;
        if (f < pair_lim) {
            d0 = row_c0[f] - row_c0[f + half];
            d1 = row_c1[f] - row_c1[f + half];
        }
        const u64 e0 = (u64)((long long)d0 >> preshift);
        const u64 e1 = (u64)((long long)d1 >> preshift);
        p0 |= (e0 & lane_mask) << (nbits * lane);
        p1 |= (e1 & lane_mask) << (nbits * lane);
    }
    const int log_bits = pg::log_bits_for_nbits(nbits);
    u64 ps0, ps1;
    const Share G = pg::msb_tree<true>(
        st, p0, p1, pg::TREE_PACK[log_bits - 3], &ps0, &ps1);
    const u64 rbits = (u64)curand(st);
    const u64 rrbbits = (u64)curand(st);
    const int hbits = nbits >> 1;
    #pragma unroll 1
    for (int lane = 0; lane < LANES; ++lane) {
        const u64 rr = amax_cc::random_u64(st);
        const u64 s0 = ((G.s0 >> (lane * hbits)) ^
                        (ps0 >> (nbits * lane + nbits - 1))) & 1ULL;
        const u64 s1 = ((G.s1 >> (lane * hbits)) ^
                        (ps1 >> (nbits * lane + nbits - 1))) & 1ULL;
        const Share m = pg::b2a_lane(
            (rbits >> lane) & 1ULL, (rrbbits >> lane) & 1ULL, rr, s0, s1);
        const int f = base + lane;
        if (f < pair_lim) {
            const u64 d0 = row_c0[f] - row_c0[f + half];
            const u64 d1 = row_c1[f] - row_c1[f + half];
            u64 o0, o1;
            pg::pini_mul1(st, m.s0, m.s1, (u64)0 - d0, (u64)0 - d1, &o0, &o1);
            row_c0[f] += o0;
            row_c1[f] += o1;
        }
    }
}

template <int LANES, bool TREE, class RNG>
__device__ __noinline__ void amax_round_word_pini(MaskBlock<RNG> mblk,
                                          u64* row_c0, int row_stride,
                                             long long i, int half,
                                             int pair_lim,
                                             int words_per_row,
                                             int wcol,
                                             int nbits, int rounds, int preshift,
                                             unsigned long long seed_l,
                                             unsigned long long seed_m) {
    u64* row_c1 = row_c0 + row_stride;
    const int base = wcol * LANES;
    u64 D0[LANES], D1[LANES], E0[LANES], E1[LANES], M0[LANES], M1[LANES];
    #pragma unroll
    for (int L = 0; L < LANES; ++L) {
        const int f = base + L;
        if (f < pair_lim) {
            D0[L] = row_c0[f] - row_c0[f + half];
            D1[L] = row_c1[f] - row_c1[f + half];
        } else { D0[L] = 0; D1[L] = 0; }
        E0[L] = (u64)((long long)D0[L] >> preshift);
        E1[L] = (u64)((long long)D1[L] >> preshift);
    }
    const long long w = i * (long long)words_per_row + (long long)wcol;
    // The empty else branch keeps the unroll pragma of the next loop alive.
    if constexpr (LANES > 1) {
        pg::ltz_packed_tree<LANES, RNG>(mblk, E0, E1, nbits, seed_l, w, M0, M1);
    } else {
        (void)rounds;
    }
    #pragma unroll
    for (int L = 0; L < LANES; ++L) {
        const int f = base + L;
        if (f >= pair_lim) continue;
        RNG st;
        mask_init(&st, mblk, seed_m, (unsigned long long)(i * (long long)half + (long long)f), 0);
        u64 b0 = (u64)0 - D0[L];   // b = y - x = -(x - y), per share
        u64 b1 = (u64)0 - D1[L];
        u64 o0, o1;
        pg::pini_mul1(&st, M0[L], M1[L], b0, b1, &o0, &o1);
        row_c0[f] += o0;
        row_c1[f] += o1;
    }
}

__device__ __forceinline__ int amax_causal_np2_i(int v) {
    return v <= 1 ? 1 : (1 << (32 - __clz((unsigned int)(v - 1))));
}

__device__ __forceinline__ int amax_causal_row_lim_i(
        int Sk, int mq, long long i, bool exact_causal) {
    int sk_eff = (mq > 1) ? ((Sk - mq) + (int)(i % (long long)mq) + 1) : Sk;
    if (sk_eff > Sk) sk_eff = Sk;
    if (sk_eff < 1) sk_eff = 1;
    return exact_causal ? sk_eff : amax_causal_np2_i(sk_eff);
}

// Request more shared memory for a kernel only when a launch needs it
template <class K>
static void amax_smem_attr(K kern, size_t shmem) {
    static std::unordered_map<const void*, size_t> granted;
    size_t& g = granted[(const void*)kern];
    if (shmem > g) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem);
        g = shmem;
    }
}

struct AmaxPairWords { unsigned int w[7]; };

template <class RNG>
__device__ __forceinline__ AmaxPairWords amax_draw7(const MaskBlock<RNG>& mblk, u64 seed, u64 idx, unsigned int ord) {
    RNG st;
    mask_init_block(&st, mblk, seed, idx, ord);
    AmaxPairWords o;
    #pragma unroll
    for (int j = 0; j < 7; ++j) o.w[j] = curand(&st);
    return o;
}
template <class RNG>
__device__ __noinline__ AmaxPairWords amax_draw7_noinline(MaskBlock<RNG> mblk, u64 seed, u64 idx, unsigned int ord) {
    return amax_draw7<RNG>(mblk, seed, idx, ord);
}

// The thread's own stream, two 4-word blocks per pair.
template <class RNG, bool WIDE = mask_group_gain<RNG, 8>::value>
struct AmaxFeed {
    static const int PAIRS = 1;              // pairs per draw
    u64 seed, idx;
    unsigned int ord;
    __device__ __forceinline__ void init(u64 s, u64 i) { seed = s; idx = i; ord = 0u; }
    __device__ __forceinline__ void take(const MaskBlock<RNG>& mblk, RegStream<7>* p) {
        AmaxPairWords b;
        if constexpr (mask_philox_stream<RNG>::value) b = amax_draw7<RNG>(mblk, seed, idx, ord);
        else b = amax_draw7_noinline<RNG>(mblk, seed, idx, ord);
        ord += 2u;
        #pragma unroll
        for (int j = 0; j < 7; ++j) p->w[j] = b.w[j];
        p->i = 0;
    }
};
template <class RNG>
struct AmaxFeed<RNG, true> {
    static const int PAIRS = 2;
    u64 nonce, idx;
    unsigned int ord, zero;
    bool have;
    unsigned int hold[7];
    __device__ __forceinline__ void init(u64 s, u64 i) {
        zero = (s & MML_MASK_ZERO_BIT) ? 1u : 0u;
        nonce = s & ~MML_MASK_ZERO_BIT;
        idx = i; ord = 0u; have = false;
        #pragma unroll
        for (int j = 0; j < 7; ++j) hold[j] = 0u;
    }
    __device__ __forceinline__ void take(const MaskBlock<RNG>&, RegStream<7>* p) {
        if (have) {
            #pragma unroll
            for (int j = 0; j < 7; ++j) p->w[j] = hold[j];
            have = false;
        } else {
            const amax_cc::Blk16 b = amax_cc::gen_block(nonce, idx, ord);
            ++ord;
            #pragma unroll
            for (int j = 0; j < 7; ++j) {
                p->w[j] = zero ? 0u : b.w[j];
                hold[j] = zero ? 0u : b.w[8 + j];
            }
            have = true;
        }
        p->i = 0;
    }
};

// The seven words of slot q in shared memory: two 64-bit words in each of two planes.
__device__ __forceinline__ void amax_slot_put(u64* q0, u64* q1, int q, const RegStream<7>& p) {
    q0[2 * q] = ((u64)p.w[1] << 32) | (u64)p.w[0];
    q0[2 * q + 1] = (u64)p.w[2];
    q1[2 * q] = ((u64)p.w[4] << 32) | (u64)p.w[3];
    q1[2 * q + 1] = ((u64)p.w[6] << 32) | (u64)p.w[5];
}
__device__ __forceinline__ void amax_slot_get(const u64* q0, const u64* q1, int q, RegStream<7>* p) {
    const u64 a = q0[2 * q], c = q1[2 * q], d = q1[2 * q + 1];
    p->w[0] = (unsigned int)a; p->w[1] = (unsigned int)(a >> 32);
    p->w[2] = (unsigned int)q0[2 * q + 1];
    p->w[3] = (unsigned int)c; p->w[4] = (unsigned int)(c >> 32);
    p->w[5] = (unsigned int)d; p->w[6] = (unsigned int)(d >> 32);
    p->i = 0;
}
__host__ __device__ __forceinline__ int amax_slot_elems(int Sk, int R, int threads) {
    int m = Sk;
    while (m > 1 && R * (m >> 1) >= threads) m >>= 1;
    return m;
}
__host__ __device__ __forceinline__ bool amax_slot_in_row(int Sk, int R, int m0) { return R == 1 && 3 * m0 <= Sk; }
template <class RNG>
static size_t amax_slot_bytes(long long Sk, int R, int threads) {
    if (mask_is_hwfifo<RNG>::value) return 0;
    const int m0 = amax_slot_elems((int)Sk, R, threads);
    return amax_slot_in_row((int)Sk, R, m0) ? 0 : (size_t)R * m0 * 4 * sizeof(u64);
}

struct AmaxWords4 { unsigned int w[4]; };
template <class RNG, int N>
__device__ __forceinline__ AmaxWords4 amax_draw_block4(const MaskBlock<RNG>& mblk, u64 seed, u64 idx, unsigned int ord) {
    RNG st;
    mask_init_block(&st, mblk, seed, idx, ord);
    AmaxWords4 o;
    #pragma unroll
    for (int j = 0; j < 4; ++j) o.w[j] = j < N ? curand(&st) : 0u;
    return o;
}
template <class RNG, int N>
__device__ __noinline__ AmaxWords4 amax_draw_block4_noinline(MaskBlock<RNG> mblk, u64 seed, u64 idx, unsigned int ord) {
    return amax_draw_block4<RNG, N>(mblk, seed, idx, ord);
}
template <class RNG, bool WIDE = mask_group_gain<RNG, 8>::value>
struct AmaxFeed8 {
    u64 seed, idx;
    unsigned int ord;
    __device__ __forceinline__ void init(u64 s, u64 i) { seed = s; idx = i; ord = 0u; }
    template <int N>
    __device__ __forceinline__ AmaxWords4 block(const MaskBlock<RNG>& mblk) {
        const unsigned int o = ord++;
        if constexpr (mask_philox_stream<RNG>::value) return amax_draw_block4<RNG, N>(mblk, seed, idx, o);
        else return amax_draw_block4_noinline<RNG, N>(mblk, seed, idx, o);
    }
    __device__ __forceinline__ AmaxWords4 signs(const MaskBlock<RNG>& mblk) { return block<3>(mblk); }
    __device__ __forceinline__ void pairs_begin(const MaskBlock<RNG>&) {}
    __device__ __forceinline__ AmaxWords4 pair(const MaskBlock<RNG>& mblk, int) { return block<4>(mblk); }
};
template <class RNG>
struct AmaxFeed8<RNG, true> {
    u64 nonce, idx;
    unsigned int ord, zero;
    int used;
    unsigned int hold[15];
    unsigned int pw[16];
    __device__ __forceinline__ void init(u64 s, u64 i) {
        zero = (s & MML_MASK_ZERO_BIT) ? 1u : 0u;
        nonce = s & ~MML_MASK_ZERO_BIT;
        idx = i; ord = 0u; used = 5;
        #pragma unroll
        for (int j = 0; j < 15; ++j) hold[j] = 0u;
        #pragma unroll
        for (int j = 0; j < 16; ++j) pw[j] = 0u;
    }
    __device__ __forceinline__ AmaxWords4 signs(const MaskBlock<RNG>&) {
        if (used == 5) {
            const amax_cc::Blk16 b = amax_cc::gen_block(nonce, idx, ord);
            ++ord;
            #pragma unroll
            for (int j = 0; j < 15; ++j) hold[j] = zero ? 0u : b.w[j];
            used = 0;
        }
        AmaxWords4 o;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            o.w[j] = hold[j];
        }
        #pragma unroll
        for (int j = 0; j < 12; ++j) hold[j] = hold[j + 3];
        o.w[3] = 0u;
        ++used;
        return o;
    }
    __device__ __forceinline__ void pairs_begin(const MaskBlock<RNG>&) {
        const amax_cc::Blk16 b = amax_cc::gen_block(nonce, idx, ord);
        ++ord;
        #pragma unroll
        for (int j = 0; j < 16; ++j) pw[j] = zero ? 0u : b.w[j];
    }
    __device__ __forceinline__ AmaxWords4 pair(const MaskBlock<RNG>&, int j) {      // j: a compile-time constant after unrolling
        return AmaxWords4{{pw[4 * j], pw[4 * j + 1], pw[4 * j + 2], pw[4 * j + 3]}};
    }
};

template <class SRC, class RNG>
__device__ __forceinline__ void amax_round_word_8x8(const MaskBlock<RNG>& mblk, SRC* src, u64* c0, u64* c1,
                                                    int half, int pair_lim, int wcol, int preshift) {
    if constexpr (mask_is_hwfifo<RNG>::value) {
        u64 e0[8], e1[8], m0[8], m1[8];
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int f = 8 * wcol + l;
            u64 d0 = 0, d1 = 0;
            if (f < pair_lim) { d0 = c0[f] - c0[f + half]; d1 = c1[f] - c1[f + half]; }
            e0[l] = (u64)((long long)d0 >> preshift);
            e1[l] = (u64)((long long)d1 >> preshift);
        }
        pg::ltz_lanes_st<8, 8>(src, e0, e1, m0, m1);
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int f = 8 * wcol + l;
            if (f >= pair_lim) continue;
            const u64 d0 = c0[f] - c0[f + half], d1 = c1[f] - c1[f + half];
            u64 o0, o1;
            pg::pini_mul1(src, m0[l], m1[l], (u64)0 - d0, (u64)0 - d1, &o0, &o1);
            c0[f] += o0;
            c1[f] += o1;
        }
    } else {
        for (int base = 8 * wcol; base < 8 * wcol + 8 && base < pair_lim; base += 4) {
            unsigned int x0 = 0, x1 = 0;
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int f = base + l;
                if (f < pair_lim) {
                    x0 |= ((unsigned int)(u64)((long long)(c0[f] - c0[f + half]) >> preshift) & 0xFFu) << (8 * l);
                    x1 |= ((unsigned int)(u64)((long long)(c1[f] - c1[f + half]) >> preshift) & 0xFFu) << (8 * l);
                }
            }
            const AmaxWords4 sw = src->signs(mblk);
            const maskedml::pshort::Signs<unsigned int> g = maskedml::pshort::lane_signs<8>(x0, x1, sw.w[0], sw.w[1], sw.w[2]);
            const unsigned int z = maskedml::pshort::open_bits(g.s, g.rb, g.rrb), rb = g.rb;
            src->pairs_begin(mblk);
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int f = base + l;
                if (f < pair_lim) {
                    const AmaxWords4 pw = src->pair(mblk, l);
                    const maskedml::pshort::Share64 b = maskedml::pshort::bit_to_arith(
                        (z >> (8 * l)) & 1u, (rb >> (8 * l)) & 1u, ((u64)pw.w[0] << 32) | (u64)pw.w[1]);
                    const u64 d0 = c0[f] - c0[f + half], d1 = c1[f] - c1[f + half];
                    u64 o0, o1;
                    pg::pini_mul1_r(((u64)pw.w[2] << 32) | (u64)pw.w[3], b.s0, b.s1, (u64)0 - d0, (u64)0 - d1, &o0, &o1);
                    c0[f] += o0;
                    c1[f] += o1;
                }
            }
        }
    }
}

// The larger of x and y: x + [x < y] * (y - x)
template <class ST>
__device__ __forceinline__ void amax_pair32_smem(ST* st, u64* c0, u64* c1, int f, int half, int preshift) {
    const u64 D0 = c0[f] - c0[f + half];
    const u64 D1 = c1[f] - c1[f + half];
    const Share b = pg::ltz_st<32>(st, (u64)((long long)D0 >> preshift), (u64)((long long)D1 >> preshift));
    u64 o0, o1;
    pg::pini_mul1(st, b.s0, b.s1, (u64)0 - D0, (u64)0 - D1, &o0, &o1);
    c0[f] += o0;
    c1[f] += o1;
}
template <class ST>
__device__ __forceinline__ void amax_pair32_reg(ST* st, u64& v0, u64& v1, u64 y0, u64 y1, int preshift) {
    const u64 D0 = v0 - y0;
    const u64 D1 = v1 - y1;
    const Share b = pg::ltz_st<32>(st, (u64)((long long)D0 >> preshift), (u64)((long long)D1 >> preshift));
    u64 o0, o1;
    pg::pini_mul1(st, b.s0, b.s1, (u64)0 - D0, (u64)0 - D1, &o0, &o1);
    v0 += o0;
    v1 += o1;
}

// All rounds for R rows of Sk elements in shared memory (Sk is a power of two)
template <class RNG, class LIM>
__device__ __forceinline__ bool amax_tournament32(const MaskBlock<RNG>& mblk, u64* c0, u64* c1, u64* extra, int R, int Sk,
                                                  int preshift, u64 seed, u64 idx, const LIM& lim, u64* rv0, u64* rv1) {
    const int T = (int)blockDim.x, tid = (int)threadIdx.x;
    typename std::conditional<mask_is_hwfifo<RNG>::value, RNG, AmaxFeed<RNG>>::type src;
    if constexpr (mask_is_hwfifo<RNG>::value) mask_init(&src, mblk, seed, idx, 0);
    else src.init(seed, idx);

    int m = Sk;
    int msh = 31 - __clz((unsigned int)Sk);                    // m = 1 << msh
    const bool warp_tail = Sk >= 32 && R * 32 <= T;
    const int stop = warp_tail ? 32 : 1;
    while (m > stop && R * (m >> 1) >= T) {                    // every thread has a pair: it draws for itself
        const int half = m >> 1;
        --msh;
        for (int t = tid; t < R * half; t += T) {
            const int rl = R == 1 ? 0 : t >> msh;
            const int f = R == 1 ? t : t & (half - 1);
            if (half + f < lim(rl)) {
                if constexpr (mask_is_hwfifo<RNG>::value) {
                    amax_pair32_smem(&src, c0 + rl * Sk, c1 + rl * Sk, f, half, preshift);
                } else {
                    RegStream<7> p;
                    src.take(mblk, &p);
                    amax_pair32_smem(&p, c0 + rl * Sk, c1 + rl * Sk, f, half, preshift);
                }
            }
        }
        __syncthreads();
        m = half;
    }
    const int m0 = m, m0sh = msh;
    u64 *q0 = nullptr, *q1 = nullptr;
    if constexpr (!mask_is_hwfifo<RNG>::value) {               // the words of all remaining pairs
        const bool in_row = amax_slot_in_row(Sk, R, m0);
        q0 = in_row ? c0 + m0 : extra;
        q1 = in_row ? c1 + m0 : extra + 2 * R * m0;
        for (int s = tid; s < R * m0; s += T) {
            const int rl = R == 1 ? 0 : s >> m0sh;
            const int slot = R == 1 ? s : s & (m0 - 1);
            if (slot > 0 && slot < lim(rl)) {
                RegStream<7> p;
                src.take(mblk, &p);
                amax_slot_put(q0, q1, s, p);
            }
        }
        __syncthreads();
    }
    while (m > stop) {
        const int half = m >> 1;
        --msh;
        for (int t = tid; t < R * half; t += T) {
            const int rl = R == 1 ? 0 : t >> msh;
            const int f = R == 1 ? t : t & (half - 1);
            if (half + f < lim(rl)) {
                if constexpr (mask_is_hwfifo<RNG>::value) {
                    amax_pair32_smem(&src, c0 + rl * Sk, c1 + rl * Sk, f, half, preshift);
                } else {
                    RegStream<7> p;
                    amax_slot_get(q0, q1, rl * m0 + half + f, &p);
                    amax_pair32_smem(&p, c0 + rl * Sk, c1 + rl * Sk, f, half, preshift);
                }
            }
        }
        __syncthreads();
        m = half;
    }
    if (!warp_tail) return false;
    const int rl = R == 1 ? 0 : tid >> 5;
    const int lane = tid & 31;
    if (tid < R * 32) {
        const int l = lim(rl);
        u64 v0 = lane < l ? c0[rl * Sk + lane] : 0ULL;
        u64 v1 = lane < l ? c1[rl * Sk + lane] : 0ULL;
        for (int half = 16; half > 0; half >>= 1) {
            const u64 y0 = __shfl_xor_sync(0xffffffffu, v0, half);
            const u64 y1 = __shfl_xor_sync(0xffffffffu, v1, half);
            if (lane < half && lane + half < l) {
                if constexpr (mask_is_hwfifo<RNG>::value) {
                    amax_pair32_reg(&src, v0, v1, y0, y1, preshift);
                } else {
                    RegStream<7> p;
                    amax_slot_get(q0, q1, rl * m0 + half + lane, &p);
                    amax_pair32_reg(&p, v0, v1, y0, y1, preshift);
                }
            }
        }
        *rv0 = v0;
        *rv1 = v1;
    }
    return true;
}

template <int LANES, class RNG = maskedml_aes::AesStream>
__device__ __forceinline__ void amax_pairwise_body(
        const MaskBlock<RNG>& mblk,
        const int64_t* __restrict__ x,
        const int64_t* __restrict__ am,
        int64_t* __restrict__ out,
        long long P, long long Sk_ll, int steps,
        int nbits, int rounds, int preshift,
        int R, int W0, long long hS, long long Bm,
        long long mq_ll, const AmaxSeeds& seeds,
        const int64_t* __restrict__ seedp,
        int seed_base,
        long long row_lo, long long row_hi,
        bool exact_causal) {
    extern __shared__ unsigned int amax_smem[];
    const int Sk = (int)Sk_ll;
    const int R_eff = R;
    const int row_stride = R_eff * Sk;
    u64* cur0 = (u64*)(amax_smem + mask_smem<RNG>::words);
    u64* cur1 = cur0 + row_stride;
    const long long row0 = row_lo + (long long)blockIdx.x * (long long)R_eff;
    for (int t = (int)threadIdx.x; t < row_stride; t += (int)blockDim.x) {
        int rl, f;
        rl = t / Sk; f = t % Sk;
        const long long i = row0 + (long long)rl;
        if (i < row_hi) {
            u64 v0 = (u64)x[i * Sk_ll + (long long)f];
            u64 v1 = (u64)x[(i + P) * Sk_ll + (long long)f];
            cur0[t] = v0;
            cur1[t] = v1;
        }
    }
    __syncthreads();

    amax_cont_stream_t<RNG> chacha_st;
    if constexpr (mask_group_gain<RNG, 8>::value) {
        const u64 s0 = seedp ? (u64)seedp[seed_base] : seeds.s[0];
        const u64 s1 = seedp ? (u64)seedp[seed_base + 1] : seeds.s[1];
        const u64 cnonce = amax_chacha_mix_nonce(s0, s1);
        const u64 cidx = (u64)row0 * (u64)blockDim.x + (u64)threadIdx.x;
        amax_cc::init(&chacha_st, cnonce, cidx);
    } else if constexpr (mask_philox_stream<RNG>::value) {
        const u64 s0 = seedp ? (u64)seedp[seed_base] : seeds.s[0];
        const u64 s1 = seedp ? (u64)seedp[seed_base + 1] : seeds.s[1];
        const u64 cnonce = maskedml_philox::philox_mix_nonce(s0, s1);
        const u64 cidx = (u64)row0 * (u64)blockDim.x + (u64)threadIdx.x;
        chacha_st.init(cnonce, cidx);
    }

    if constexpr (LANES == 8) {
        typename std::conditional<mask_is_hwfifo<RNG>::value, RNG, AmaxFeed8<RNG>>::type src;
        const u64 seed = seedp ? (u64)seedp[seed_base] : seeds.s[0];
        const u64 idx = (u64)row0 * (u64)blockDim.x + (u64)threadIdx.x;
        if constexpr (mask_is_hwfifo<RNG>::value) mask_init(&src, mblk, seed, idx, 0);
        else src.init(seed, idx);
        for (int half = Sk >> 1; half > 0; half >>= 1) {
            const int wpr = (half + 7) >> 3;
            for (int t = (int)threadIdx.x; t < R_eff * wpr; t += (int)blockDim.x) {
                const int rl = t / wpr;
                const int wcol = t % wpr;
                const long long i = row0 + (long long)rl;
                if (i >= row_hi) continue;
                int pair_lim = half;
                if (8 * wcol < pair_lim)
                    amax_round_word_8x8(mblk, &src, cur0 + rl * Sk, cur1 + rl * Sk, half, pair_lim, wcol, preshift);
            }
            __syncthreads();
        }
        for (int t = (int)threadIdx.x; t < R_eff; t += (int)blockDim.x) {
            const long long i = row0 + (long long)t;
            if (i < row_hi) {
                out[i] = (int64_t)cur0[t * Sk];
                out[i + P] = (int64_t)cur1[t * Sk];
            }
        }
        return;
    }

    int m = Sk;
    int r = 0;
    const int smem_stop_m = 1;

    for (; r < steps && m > smem_stop_m; ++r) {
        const int half = m >> 1;
        const int words_per_row = (half + LANES - 1) / LANES;
        const unsigned long long seed_l =
            (mask_group_gain<RNG, 8>::value || mask_philox_stream<RNG>::value) ? 0ULL
            : (seedp ? (unsigned long long)seedp[seed_base + 2 * r] : seeds.s[2 * r]);
        const unsigned long long seed_m =
            (mask_group_gain<RNG, 8>::value || mask_philox_stream<RNG>::value) ? 0ULL
            : (seedp ? (unsigned long long)seedp[seed_base + 2 * r + 1] : seeds.s[2 * r + 1]);
        const int total_items = R_eff * words_per_row;
        for (int t = (int)threadIdx.x; t < total_items; t += (int)blockDim.x) {
            int rl, wcol;
            rl = t / words_per_row; wcol = t % words_per_row;
            const long long i = row0 + (long long)rl;
            if (i < row_hi) {
                int pair_lim = half;
                if (wcol * LANES < pair_lim) {
                    if constexpr (mask_group_gain<RNG, 8>::value) {
                        amax_round_word_chacha<LANES>(
                            &chacha_st, cur0 + rl * Sk, row_stride,
                            half, pair_lim, wcol, nbits, rounds, preshift);
                    } else if constexpr (mask_philox_stream<RNG>::value) {
                        amax_round_word_philox<LANES>(
                            &chacha_st, cur0 + rl * Sk, row_stride,
                            half, pair_lim, wcol, nbits, rounds, preshift);
                    } else {
                        amax_round_word_pini<LANES, true, RNG>(
                            mblk, cur0 + rl * Sk, row_stride, i, half, pair_lim,
                            words_per_row, wcol, nbits, rounds, preshift,
                            seed_l, seed_m);
                    }
                }
            }
        }
        __syncthreads();
        m = half;
    }
    (void)W0;
    for (int t = (int)threadIdx.x; t < R_eff; t += (int)blockDim.x) {
        const long long i = row0 + (long long)t;
        if (i < row_hi) {
            out[i] = (int64_t)cur0[t * Sk];
            out[i + P] = (int64_t)cur1[t * Sk];
        }
    }
}

template <bool AMASK, int RFIX, bool CAUSAL, class RNG>
__device__ __forceinline__ void amax_pairwise_body32(
        const MaskBlock<RNG>& mblk,
        const int64_t* __restrict__ x,
        const int64_t* __restrict__ am,
        int64_t* __restrict__ out,
        long long P, long long Sk_ll, int preshift, int R_, long long hS, long long Bm,
        long long mq_ll, const AmaxSeeds& seeds,
        const int64_t* __restrict__ seedp,
        int seed_base, long long row_lo, long long row_hi, bool exact_causal) {
    extern __shared__ unsigned int amax_smem[];
    const int Sk = (int)Sk_ll, mq = (int)mq_ll;
    const int R = (RFIX != 0) ? 1 : R_;
    const int row_stride = R * Sk;
    u64* cur0 = (u64*)(amax_smem + mask_smem<RNG>::words);
    u64* cur1 = cur0 + row_stride;
    const long long row0 = row_lo + (long long)blockIdx.x * (long long)R;
    if (RFIX != 0 && row0 >= row_hi) return;
    const int lim_fix = RFIX == 0 ? 0 : CAUSAL ? amax_causal_row_lim_i(Sk, mq, row0, exact_causal) : Sk;
    const auto lim = [=](int rl) {
        if (RFIX != 0) return lim_fix;
        const long long i = row0 + (long long)rl;
        return i >= row_hi ? 0 : CAUSAL ? amax_causal_row_lim_i(Sk, mq, i, exact_causal) : Sk;
    };
    const long long amr_fix = (RFIX != 0 && AMASK) ? (((row0 / hS) * mq_ll + (row0 % mq_ll)) * Sk_ll) : 0LL;
    const long long am_p1_off = AMASK ? ((Bm * mq_ll) * Sk_ll) : 0LL;
    const int sk_shift = 31 - __clz((unsigned int)Sk);
    for (int t = (int)threadIdx.x; t < row_stride; t += (int)blockDim.x) {
        const int rl = (RFIX != 0) ? 0 : t >> sk_shift;
        const int f = (RFIX != 0) ? t : t & (Sk - 1);
        if (f >= lim(rl)) continue;
        const long long i = row0 + (long long)rl;
        u64 v0 = (u64)x[i * Sk_ll + (long long)f];
        u64 v1 = (u64)x[(i + P) * Sk_ll + (long long)f];
        if constexpr (AMASK) {
            const long long amr = (RFIX != 0) ? amr_fix : (((i / hS) * mq_ll + (i % mq_ll)) * Sk_ll);
            v0 += (u64)am[amr + (long long)f];
            v1 += (u64)am[amr + am_p1_off + (long long)f];
        }
        cur0[t] = v0;
        cur1[t] = v1;
    }
    __syncthreads();
    const u64 seed = seedp ? (u64)seedp[seed_base] : seeds.s[0];
    u64 v0 = 0, v1 = 0;
    if (amax_tournament32<RNG>(mblk, cur0, cur1, cur1 + row_stride, R, Sk, preshift, seed,
                               (u64)row0 * (u64)blockDim.x + (u64)threadIdx.x, lim, &v0, &v1)) {
        const int rl = (int)threadIdx.x >> 5;
        if ((threadIdx.x & 31) == 0 && rl < R && lim(rl) > 0) {
            out[row0 + rl] = (int64_t)v0;
            out[row0 + rl + P] = (int64_t)v1;
        }
        return;
    }
    for (int t = (int)threadIdx.x; t < R; t += (int)blockDim.x) {
        if (lim(t) > 0) {
            out[row0 + t] = (int64_t)cur0[t * Sk];
            out[row0 + t + P] = (int64_t)cur1[t * Sk];
        }
    }
}

#define AMAX_PAIRWISE_ARGS                                                     \
    const int64_t* __restrict__ x, const int64_t* __restrict__ am,             \
    int64_t* __restrict__ out, long long P, long long Sk, int steps,           \
    int nbits, int rounds, int preshift, int R, int W0, long long hS,          \
    long long Bm, long long mq, const __grid_constant__ AmaxSeeds seeds,       \
    const int64_t* __restrict__ seedp, int seed_base,                          \
    long long row_lo, long long row_hi, bool exact_causal
#define AMAX_PAIRWISE_PASS                                                     \
    x, am, out, P, Sk, steps, nbits, rounds, preshift, R, W0, hS, Bm, mq,      \
    seeds, seedp, seed_base, row_lo, row_hi, exact_causal
#define AMAX_PAIRWISE_PASS32                                                   \
    x, am, out, P, Sk, preshift, R, hS, Bm, mq, seeds, seedp, seed_base,       \
    row_lo, row_hi, exact_causal

template <int LANES, bool TREE, bool AMASK, bool PINI, int RFIX = 0,
          int FASTIDX = 0, bool CAUSAL = false,
          class RNG = maskedml_aes::AesStream, int NB = 0>
__global__ void amax_pairwise_kernel(AMAX_PAIRWISE_ARGS) {
    MaskBlock<RNG> mblk;
    if constexpr (NB == 32) {
        static_assert(LANES == 1 && (RFIX != 0 || FASTIDX != 0), "the 32-bit form: one lane, a power of two of elements");
        amax_pairwise_body32<AMASK, RFIX, CAUSAL, RNG>(mblk, AMAX_PAIRWISE_PASS32);
    } else {
        amax_pairwise_body<LANES, RNG>(
            mblk, AMAX_PAIRWISE_PASS);
    }
}

#define AMAX_PW_PHILOX_LB3(AM, CS)                                             \
template <>                                                                    \
__global__ void __launch_bounds__(256, 3)                                      \
amax_pairwise_kernel<1, true, AM, true, 1, 0, CS, PhiloxStream, 32>(           \
    AMAX_PAIRWISE_ARGS) {                                                      \
    MaskBlock<PhiloxStream> mblk;                                              \
    amax_pairwise_body32<AM, 1, CS, PhiloxStream>(mblk, AMAX_PAIRWISE_PASS32); \
}
AMAX_PW_PHILOX_LB3(true, true)
AMAX_PW_PHILOX_LB3(true, false)
AMAX_PW_PHILOX_LB3(false, true)
AMAX_PW_PHILOX_LB3(false, false)
#undef AMAX_PW_PHILOX_LB3

#undef AMAX_PAIRWISE_ARGS
#undef AMAX_PAIRWISE_PASS
#undef AMAX_PAIRWISE_PASS32

template <class S>
__device__ __forceinline__ Share amax_ltz_rt(S* st, u64 v0, u64 v1, int nbits) {
    if (nbits == 32) return pg::ltz_st<32>(st, v0, v1);
    if (nbits == 64) return pg::ltz_st<64>(st, v0, v1);
    if (nbits == 16) return pg::ltz_st<16>(st, v0, v1);
    return pg::ltz_st<8>(st, v0, v1);
}

struct AmaxShare { u64 s0; u64 s1; };
struct AmaxFbOut { u64 o0; u64 o1; unsigned int ctr; };

__device__ __noinline__ AmaxFbOut amax_philox_fb_l1_tree(
        unsigned int k0, unsigned int k1,
        unsigned int sub_lo, unsigned int sub_hi, unsigned int ctr,
        u64 E0, u64 E1, u64 D0, u64 D1, int nbits) {
    maskedml_philox::PhiloxContStream<true> fb;
    fb.k0 = k0; fb.k1 = k1; fb.sub_lo = sub_lo; fb.sub_hi = sub_hi; fb.ctr = ctr; fb.have = 0;
    const Share out = amax_ltz_rt(&fb, E0, E1, nbits);
    u64 o0, o1;
    pg::pini_mul1(&fb, out.s0, out.s1, (u64)0 - D0, (u64)0 - D1, &o0, &o1);
    return AmaxFbOut{o0, o1, fb.ctr};
}

// One pair in shared memory: compare and select.
template <bool NOINLINE_REFILL>
__device__ __forceinline__ void amax_pair_philox(maskedml_philox::PhiloxContStream<NOINLINE_REFILL>* st,
        u64* row_c0, int row_stride, int half, int f, int nbits, int preshift) {
    u64* row_c1 = row_c0 + row_stride;
    const u64 E0 = (u64)((long long)(row_c0[f] - row_c0[f + half]) >> preshift);
    const u64 E1 = (u64)((long long)(row_c1[f] - row_c1[f + half]) >> preshift);
    if (nbits == 32) {
        st->reset_phase();                      // 7 of the 8 words of two blocks
        const Share out = pg::ltz_st<32>(st, E0, E1);
        const u64 D0 = row_c0[f] - row_c0[f + half];
        const u64 D1 = row_c1[f] - row_c1[f + half];
        u64 o0, o1;
        pg::pini_mul1(st, out.s0, out.s1, (u64)0 - D0, (u64)0 - D1, &o0, &o1);
        row_c0[f] += o0;
        row_c1[f] += o1;
    } else {
        st->reset_phase();
        const u64 D0 = row_c0[f] - row_c0[f + half];
        const u64 D1 = row_c1[f] - row_c1[f + half];
        const AmaxFbOut r = amax_philox_fb_l1_tree(
            st->k0, st->k1, st->sub_lo, st->sub_hi, st->ctr, E0, E1, D0, D1, nbits);
        st->ctr = r.ctr;
        row_c0[f] += r.o0;
        row_c1[f] += r.o1;
    }
}

__device__ __forceinline__ void amax_pair_chacha(amax_cc::Stream* st,
        u64* row_c0, int row_stride, int half, int f, int nbits, int preshift) {
    u64* row_c1 = row_c0 + row_stride;
    const u64 D0 = row_c0[f] - row_c0[f + half];
    const u64 D1 = row_c1[f] - row_c1[f + half];
    const u64 E0 = (u64)((long long)D0 >> preshift);
    const u64 E1 = (u64)((long long)D1 >> preshift);
    const Share out = amax_ltz_rt(st, E0, E1, nbits);
    u64 o0, o1;
    pg::pini_mul1(st, out.s0, out.s1, (u64)0 - D0, (u64)0 - D1, &o0, &o1);
    row_c0[f] += o0;
    row_c1[f] += o1;
}

template <bool NOINLINE_REFILL>
__device__ __forceinline__ AmaxShare amax_round_reg_philox(
        maskedml_philox::PhiloxContStream<NOINLINE_REFILL>* st,
        u64 v0, u64 v1, u64 y0, u64 y1, int nbits, int preshift) {
    const u64 D0 = v0 - y0;
    const u64 D1 = v1 - y1;
    const u64 E0 = (u64)((long long)D0 >> preshift);
    const u64 E1 = (u64)((long long)D1 >> preshift);
    u64 o0, o1;
    if (nbits == 32) {
        st->reset_phase();
        const Share out = pg::ltz_st<32>(st, E0, E1);
        pg::pini_mul1(st, out.s0, out.s1, (u64)0 - D0, (u64)0 - D1, &o0, &o1);
    } else {
        st->reset_phase();
        const AmaxFbOut r = amax_philox_fb_l1_tree(
            st->k0, st->k1, st->sub_lo, st->sub_hi, st->ctr, E0, E1, D0, D1, nbits);
        st->ctr = r.ctr;
        o0 = r.o0; o1 = r.o1;
    }
    return AmaxShare{v0 + o0, v1 + o1};
}

__device__ __forceinline__ AmaxShare amax_round_reg_chacha(
        amax_cc::Stream* st, u64 v0, u64 v1, u64 y0, u64 y1, int nbits, int preshift) {
    const u64 D0 = v0 - y0;
    const u64 D1 = v1 - y1;
    const u64 E0 = (u64)((long long)D0 >> preshift);
    const u64 E1 = (u64)((long long)D1 >> preshift);
    const Share out = amax_ltz_rt(st, E0, E1, nbits);
    u64 o0, o1;
    pg::pini_mul1(st, out.s0, out.s1, (u64)0 - D0, (u64)0 - D1, &o0, &o1);
    return AmaxShare{v0 + o0, v1 + o1};
}

template <bool NOINLINE_REFILL>
__device__ __forceinline__ void amax_round0_direct_gmem_philox(
        maskedml_philox::PhiloxContStream<NOINLINE_REFILL>* st,
        u64 x0, u64 x1, u64 y0, u64 y1,
        u64* dst_c0, u64* dst_c1, int f, int nbits, int preshift) {
    dst_c0[f] = x0;
    dst_c1[f] = x1;
    const u64 D0 = x0 - y0;
    const u64 D1 = x1 - y1;
    const u64 E0 = (u64)((long long)D0 >> preshift);
    const u64 E1 = (u64)((long long)D1 >> preshift);
    u64 o0, o1;
    if (nbits == 32) {
        st->reset_phase();
        const Share out = pg::ltz_st<32>(st, E0, E1);
        pg::pini_mul1(st, out.s0, out.s1, (u64)0 - D0, (u64)0 - D1, &o0, &o1);
    } else {
        st->reset_phase();
        const AmaxFbOut r = amax_philox_fb_l1_tree(
            st->k0, st->k1, st->sub_lo, st->sub_hi, st->ctr, E0, E1, D0, D1, nbits);
        st->ctr = r.ctr;
        o0 = r.o0; o1 = r.o1;
    }
    dst_c0[f] += o0;
    dst_c1[f] += o1;
}

__device__ __forceinline__ void amax_round0_direct_gmem_chacha(
        amax_cc::Stream* st, u64 x0, u64 x1, u64 y0, u64 y1,
        u64* dst_c0, u64* dst_c1, int f, int nbits, int preshift) {
    const u64 D0 = x0 - y0;
    const u64 D1 = x1 - y1;
    const u64 E0 = (u64)((long long)D0 >> preshift);
    const u64 E1 = (u64)((long long)D1 >> preshift);
    const Share out = amax_ltz_rt(st, E0, E1, nbits);
    u64 o0, o1;
    pg::pini_mul1(st, out.s0, out.s1, (u64)0 - D0, (u64)0 - D1, &o0, &o1);
    dst_c0[f] = x0 + o0;
    dst_c1[f] = x1 + o1;
}

template <class RNG>
__device__ __forceinline__ void amax_cmp_sel(
        const MaskBlock<RNG>& mblk, u64 E0, u64 E1, u64 D0, u64 D1, int nbits,
        unsigned long long seed_l, long long w, u64* o0, u64* o1) {
    RNG st;
    mask_init(&st, mblk, seed_l, (unsigned long long)w, 0);
    const Share b = amax_ltz_rt(&st, E0, E1, nbits);
    pg::pini_mul1(&st, b.s0, b.s1, (u64)0 - D0, (u64)0 - D1, o0, o1);
}

template <class RNG>
__device__ __noinline__ void amax_round_word_l1_tree(
        MaskBlock<RNG> mblk,
        u64* row_c0, int row_stride,
        long long w, int half, int f,
        int nbits, int preshift,
        unsigned long long seed_l, unsigned long long seed_m) {
    u64* row_c1 = row_c0 + row_stride;
    const u64 D0 = row_c0[f] - row_c0[f + half];
    const u64 D1 = row_c1[f] - row_c1[f + half];
    const u64 E0 = (u64)((long long)D0 >> preshift);
    const u64 E1 = (u64)((long long)D1 >> preshift);
    u64 o0, o1;
    amax_cmp_sel<RNG>(mblk, E0, E1, D0, D1, nbits, seed_l, w, &o0, &o1);
    row_c0[f] += o0;
    row_c1[f] += o1;
}

template <bool TREE, class RNG>
__device__ __noinline__ AmaxShare amax_round_reg_pini(MaskBlock<RNG> mblk,
                                                      u64 D0, u64 D1,
                                                      long long w,
                                                      int nbits, int preshift,
                                                      unsigned long long seed_l,
                                                      unsigned long long seed_m) {
    const u64 E0 = (u64)((long long)D0 >> preshift);
    const u64 E1 = (u64)((long long)D1 >> preshift);
    u64 o0, o1;
    amax_cmp_sel<RNG>(mblk, E0, E1, D0, D1, nbits, seed_l, w, &o0, &o1);
    return AmaxShare{o0, o1};
}

template <class RNG>
__device__ __noinline__ void amax_round0_direct_gmem_pini(
        MaskBlock<RNG> mblk,
        u64 x0, u64 x1, u64 y0, u64 y1,
        u64* dst_c0, int half0,
        long long i, int f,
        int nbits, int preshift,
        unsigned long long seed_l, unsigned long long seed_m) {
    u64* dst_c1 = dst_c0 + half0;
    const u64 D0 = x0 - y0;
    const u64 D1 = x1 - y1;
    const u64 E0 = (u64)((long long)D0 >> preshift);
    const u64 E1 = (u64)((long long)D1 >> preshift);
    const long long w = i * (long long)half0 + (long long)f;
    u64 o0, o1;
    amax_cmp_sel<RNG>(mblk, E0, E1, D0, D1, nbits, seed_l, w, &o0, &o1);
    dst_c0[f] = x0 + o0;
    dst_c1[f] = x1 + o1;
}

template <bool AMASK, bool CAUSAL, int MIN_B, class RNG>
__global__ void __launch_bounds__(256, MIN_B)
amax_pairwise_32k_kernel(const int64_t* __restrict__ x,
                         const int64_t* __restrict__ am,
                         int64_t* __restrict__ out,
                         long long P, long long Sk_ll, int steps,
                         int nbits, int rounds, int preshift,
                         long long hS, long long Bm, long long mq_ll,
                         const __grid_constant__ AmaxSeeds seeds,
                         const int64_t* __restrict__ seedp,
                         int seed_base,
                         long long row_lo, long long row_hi,
                         bool exact_causal) {
    MaskBlock<RNG> mblk;
    extern __shared__ unsigned int amax_smem[];
    const int Sk = (int)Sk_ll;
    const int mq = (int)mq_ll;
    const int half0 = Sk >> 1;
    u64* cur0 = (u64*)(amax_smem + mask_smem<RNG>::words);
    u64* cur1 = cur0 + half0;
    const long long i = row_lo + (long long)blockIdx.x;
    if (i >= row_hi) return;
    const int rlim = amax_causal_row_lim_i(Sk, mq, i, exact_causal);

    amax_cont_stream_t<RNG, false> chacha_st;
    if constexpr (mask_group_gain<RNG, 8>::value) {
        const u64 s0 = seedp ? (u64)seedp[seed_base] : seeds.s[0];
        const u64 s1 = seedp ? (u64)seedp[seed_base + 1] : seeds.s[1];
        const u64 cnonce = amax_chacha_mix_nonce(s0, s1);
        const u64 cidx = (u64)i * (u64)blockDim.x + (u64)threadIdx.x;
        amax_cc::init(&chacha_st, cnonce, cidx);
    } else if constexpr (mask_philox_stream<RNG>::value) {
        const u64 s0 = seedp ? (u64)seedp[seed_base] : seeds.s[0];
        const u64 s1 = seedp ? (u64)seedp[seed_base + 1] : seeds.s[1];
        const u64 cnonce = maskedml_philox::philox_mix_nonce(s0, s1);
        const u64 cidx = (u64)i * (u64)blockDim.x + (u64)threadIdx.x;
        chacha_st.init(cnonce, cidx);
    }

    const int cmp0 = ((rlim > half0) ? ((rlim - half0 < half0) ? (rlim - half0) : half0) : 0);
    if (cmp0 > 0) {
        const unsigned long long seed_l0 =
            (mask_group_gain<RNG, 8>::value || mask_philox_stream<RNG>::value) ? 0ULL
            : (seedp ? (unsigned long long)seedp[seed_base] : seeds.s[0]);
        const unsigned long long seed_m0 =
            (mask_group_gain<RNG, 8>::value || mask_philox_stream<RNG>::value) ? 0ULL
            : (seedp ? (unsigned long long)seedp[seed_base + 1] : seeds.s[1]);
        for (int f = (int)threadIdx.x; f < cmp0; f += (int)blockDim.x) {
            u64 x0 = (u64)x[i * Sk_ll + (long long)f];
            u64 x1 = (u64)x[(i + P) * Sk_ll + (long long)f];
            u64 y0 = (u64)x[i * Sk_ll + (long long)(f + half0)];
            u64 y1 = (u64)x[(i + P) * Sk_ll + (long long)(f + half0)];
            if constexpr (mask_group_gain<RNG, 8>::value) {
                amax_round0_direct_gmem_chacha(
                    &chacha_st, x0, x1, y0, y1, cur0, cur1, f, nbits, preshift);
            } else if constexpr (mask_philox_stream<RNG>::value) {
                amax_round0_direct_gmem_philox(
                    &chacha_st, x0, x1, y0, y1, cur0, cur1, f, nbits, preshift);
            } else {
                amax_round0_direct_gmem_pini<RNG>(
                    mblk, x0, x1, y0, y1, cur0, half0, i, f,
                    nbits, preshift, seed_l0, seed_m0);
            }
        }
    }
    const int copy_hi = (rlim < half0) ? rlim : half0;
    for (int f = cmp0 + (int)threadIdx.x; f < copy_hi; f += (int)blockDim.x) {
        u64 v0 = (u64)x[i * Sk_ll + (long long)f];
        u64 v1 = (u64)x[(i + P) * Sk_ll + (long long)f];
        cur0[f] = v0;
        cur1[f] = v1;
    }
    __syncthreads();

    int m = half0;
    int r = 1;
    for (; r < steps && m > 32; ++r) {
        const int half = m >> 1;
        const unsigned long long seed_l =
            (mask_group_gain<RNG, 8>::value || mask_philox_stream<RNG>::value) ? 0ULL
            : (seedp ? (unsigned long long)seedp[seed_base + 2 * r] : seeds.s[2 * r]);
        const unsigned long long seed_m =
            (mask_group_gain<RNG, 8>::value || mask_philox_stream<RNG>::value) ? 0ULL
            : (seedp ? (unsigned long long)seedp[seed_base + 2 * r + 1] : seeds.s[2 * r + 1]);
        int pair_lim = half;
        const int diff = rlim - half;
        pair_lim = (diff <= 0) ? 0 : (diff < half ? diff : half);
        if (pair_lim > 0) {
            for (int wcol = (int)threadIdx.x; wcol < pair_lim; wcol += (int)blockDim.x) {
                if constexpr (mask_group_gain<RNG, 8>::value) {
                    amax_pair_chacha(&chacha_st, cur0, half0, half, wcol, nbits, preshift);
                } else if constexpr (mask_philox_stream<RNG>::value) {
                    amax_pair_philox(&chacha_st, cur0, half0, half, wcol, nbits, preshift);
                } else {
                    amax_round_word_l1_tree<RNG>(
                        mblk, cur0, half0, i * (long long)half + (long long)wcol,
                        half, wcol, nbits, preshift, seed_l, seed_m);
                }
            }
        }
        __syncthreads();
        m = half;
    }
    if (threadIdx.x < 32) {
        const int lane = (int)threadIdx.x;
        u64 v0 = (lane < rlim) ? cur0[lane] : 0ULL;
        u64 v1 = (lane < rlim) ? cur1[lane] : 0ULL;
        for (; r < steps; ++r) {
            const int half = m >> 1;
            const u64 y0 = __shfl_xor_sync(0xffffffffu, v0, half);
            const u64 y1 = __shfl_xor_sync(0xffffffffu, v1, half);
            if (lane < half && ((lane + half < rlim))) {
                if constexpr (mask_group_gain<RNG, 8>::value) {
                    AmaxShare res = amax_round_reg_chacha(
                        &chacha_st, v0, v1, y0, y1, nbits, preshift);
                    v0 = res.s0;
                    v1 = res.s1;
                } else if constexpr (mask_philox_stream<RNG>::value) {
                    AmaxShare res = amax_round_reg_philox(
                        &chacha_st, v0, v1, y0, y1, nbits, preshift);
                    v0 = res.s0;
                    v1 = res.s1;
                } else {
                    const unsigned long long seed_l = seedp
                        ? (unsigned long long)seedp[seed_base + 2 * r] : seeds.s[2 * r];
                    const unsigned long long seed_m = seedp
                        ? (unsigned long long)seedp[seed_base + 2 * r + 1] : seeds.s[2 * r + 1];
                    AmaxShare dlt = amax_round_reg_pini<true, RNG>(
                        mblk, v0 - y0, v1 - y1, i * (long long)half + (long long)lane,
                        nbits, preshift, seed_l, seed_m);
                    v0 += dlt.s0;
                    v1 += dlt.s1;
                }
            }
            m = half;
        }
        if (lane == 0) {
            out[i] = (int64_t)v0;
            out[i + P] = (int64_t)v1;
        }
    }
}

template <bool AMASK, class RNG>
__device__ __forceinline__ void amax_splitrow_stage1_body(
        const MaskBlock<RNG>& mblk,
        const int64_t* __restrict__ x,
        const int64_t* __restrict__ am,
        int64_t* __restrict__ part,
        long long P, long long Sk_ll,
        int s_row, int steps_s1,
        int nbits, int rounds, int preshift,
        long long hS, long long Bm, long long mq_ll,
        const AmaxSeeds& seeds,
        const int64_t* __restrict__ seedp,
        int seed_base) {
    extern __shared__ unsigned int amax_smem[];
    const int Sk = (int)Sk_ll;
    const int chunk = Sk / s_row;
    u64* cur0 = (u64*)(amax_smem + mask_smem<RNG>::words);
    u64* cur1 = cur0 + chunk;

    const long long bid = (long long)blockIdx.x;
    const long long i = bid / (long long)s_row;
    const int sp = (int)(bid % (long long)s_row);
    if (i >= P) return;

    const int f_off = sp * chunk;
    const long long amr = AMASK ? ((i / hS) * mq_ll + (i % mq_ll)) * Sk_ll : 0;
    for (int f = (int)threadIdx.x; f < chunk; f += (int)blockDim.x) {
        u64 v0 = (u64)x[i * Sk_ll + (long long)(f_off + f)];
        u64 v1 = (u64)x[(i + P) * Sk_ll + (long long)(f_off + f)];
        if constexpr (AMASK) {
            v0 += (u64)am[amr + (long long)(f_off + f)];
            v1 += (u64)am[amr + (Bm * mq_ll) * Sk_ll + (long long)(f_off + f)];
        }
        cur0[f] = v0;
        cur1[f] = v1;
    }
    __syncthreads();
    const u64 seed = seedp ? (u64)seedp[seed_base] : seeds.s[0];
    u64 v0 = 0, v1 = 0;
    const bool in_reg = amax_tournament32<RNG>(mblk, cur0, cur1, cur1 + chunk, 1, chunk, preshift, seed,
                                               (u64)bid * (u64)blockDim.x + (u64)threadIdx.x,
                                               [=](int) { return chunk; }, &v0, &v1);
    if (threadIdx.x == 0) {
        part[i * (long long)s_row + sp] = (int64_t)(in_reg ? v0 : cur0[0]);
        part[(i + P) * (long long)s_row + sp] = (int64_t)(in_reg ? v1 : cur1[0]);
    }
}

template <bool AMASK, class RNG, int NB = 0>
__global__ void amax_splitrow_stage1_kernel(const int64_t* __restrict__ x,
                                            const int64_t* __restrict__ am,
                                            int64_t* __restrict__ part,
                                            long long P, long long Sk,
                                            int s_row, int steps_s1,
                                            int nbits, int rounds, int preshift,
                                            long long hS, long long Bm, long long mq,
                                            const __grid_constant__ AmaxSeeds seeds,
                                            const int64_t* __restrict__ seedp,
                                            int seed_base) {
    MaskBlock<RNG> mblk;
    amax_splitrow_stage1_body<AMASK, RNG>(
        mblk, x, am, part, P, Sk, s_row, steps_s1, nbits, rounds, preshift,
        hS, Bm, mq, seeds, seedp, seed_base);
}

template <>
__global__ void __launch_bounds__(256, 3)
amax_splitrow_stage1_kernel<true, PhiloxStream, 32>(
        const int64_t* __restrict__ x, const int64_t* __restrict__ am,
        int64_t* __restrict__ part, long long P, long long Sk,
        int s_row, int steps_s1, int nbits, int rounds, int preshift,
        long long hS, long long Bm, long long mq,
        const __grid_constant__ AmaxSeeds seeds,
        const int64_t* __restrict__ seedp, int seed_base) {
    MaskBlock<PhiloxStream> mblk;
    amax_splitrow_stage1_body<true, PhiloxStream>(
        mblk, x, am, part, P, Sk, s_row, steps_s1, nbits, rounds, preshift,
        hS, Bm, mq, seeds, seedp, seed_base);
}

template <>
__global__ void __launch_bounds__(256, 3)
amax_splitrow_stage1_kernel<false, PhiloxStream, 32>(
        const int64_t* __restrict__ x, const int64_t* __restrict__ am,
        int64_t* __restrict__ part, long long P, long long Sk,
        int s_row, int steps_s1, int nbits, int rounds, int preshift,
        long long hS, long long Bm, long long mq,
        const __grid_constant__ AmaxSeeds seeds,
        const int64_t* __restrict__ seedp, int seed_base) {
    MaskBlock<PhiloxStream> mblk;
    amax_splitrow_stage1_body<false, PhiloxStream>(
        mblk, x, am, part, P, Sk, s_row, steps_s1, nbits, rounds, preshift,
        hS, Bm, mq, seeds, seedp, seed_base);
}

template <class RNG>
__device__ __forceinline__ void amax_splitrow_stage2_body(
        const MaskBlock<RNG>& mblk,
        const int64_t* __restrict__ part,
        int64_t* __restrict__ out,
        long long P, int s_row,
        int steps_s1, int steps,
        int nbits, int preshift,
        const AmaxSeeds& seeds,
        const int64_t* __restrict__ seedp,
        int seed_base) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const long long i = (long long)blockIdx.x * 8LL + (long long)warp;
    if (i >= P) return;
    const u64 seed = seedp ? (u64)seedp[seed_base + 2 * steps_s1] : seeds.s[2 * steps_s1];
    const u64 idx = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    typename std::conditional<mask_is_hwfifo<RNG>::value, RNG, AmaxFeed<RNG>>::type src;
    extern __shared__ unsigned int amax_smem[];
    u64* q0 = (u64*)(amax_smem + mask_smem<RNG>::words) + warp * 32;     // 8 slots of 4 words a row
    u64* q1 = q0 + 16;
    if constexpr (mask_is_hwfifo<RNG>::value) {
        mask_init(&src, mblk, seed, idx, 0);
    } else {
        src.init(seed, idx);
        #pragma unroll
        for (int j = 0; j < AmaxFeed<RNG>::PAIRS; ++j) {
            const int s = lane * AmaxFeed<RNG>::PAIRS + j;
            if (s > 0 && s < s_row) {
                RegStream<7> p;
                src.take(mblk, &p);
                amax_slot_put(q0, q1, s, p);
            }
        }
        __syncwarp();
    }
    u64 v0 = (lane < s_row) ? (u64)part[i * (long long)s_row + lane] : 0ULL;
    u64 v1 = (lane < s_row) ? (u64)part[(i + P) * (long long)s_row + lane] : 0ULL;
    for (int half = s_row >> 1; half > 0; half >>= 1) {
        const u64 y0 = __shfl_xor_sync(0xffffffffu, v0, half);
        const u64 y1 = __shfl_xor_sync(0xffffffffu, v1, half);
        if (lane < half) {
            if constexpr (mask_is_hwfifo<RNG>::value) {
                amax_pair32_reg(&src, v0, v1, y0, y1, preshift);
            } else {
                RegStream<7> p;
                amax_slot_get(q0, q1, half + lane, &p);
                amax_pair32_reg(&p, v0, v1, y0, y1, preshift);
            }
        }
    }
    if (lane == 0) {
        out[i] = (int64_t)v0;
        out[i + P] = (int64_t)v1;
    }
}

template <class RNG, int NB = 0>
__global__ void amax_splitrow_stage2_kernel(const int64_t* __restrict__ part,
                                            int64_t* __restrict__ out,
                                            long long P, int s_row,
                                            int steps_s1, int steps,
                                            int nbits, int preshift,
                                            const __grid_constant__ AmaxSeeds seeds,
                                            const int64_t* __restrict__ seedp,
                                            int seed_base) {
    MaskBlock<RNG> mblk;
    amax_splitrow_stage2_body<RNG>(
        mblk, part, out, P, s_row, steps_s1, steps, nbits, preshift,
        seeds, seedp, seed_base);
}

static int amax_optin_smem() {
    static int cached[16] = {0};
    int dev = 0;
    int v = 48 * 1024;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
        return v;
    }
    if (cached[dev] == 0) {
        cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                               dev);
        cached[dev] = v;
    }
    return cached[dev];
}

int amax_cuda_optin_smem() { return amax_optin_smem(); }

void amax_cuda_launch(const int64_t* x, const int64_t* am, int64_t* out,
                      long long P, long long Sk, int steps,
                      int nbits, int lanes, int rounds, int preshift,
                      long long hS, long long mq,
                      const unsigned long long* seeds,
                      cudaStream_t stream,
                      const int64_t* seedp, int seed_base, bool causal,
                      int64_t* scratch = nullptr) {
    AmaxSeeds sd;
    for (int k = 0; k < 26; ++k) sd.s[k] = (k < 2 * steps) ? seeds[k] : 0ULL;
    const long long Bm = (am != nullptr && hS > 0) ? P / hS : 0;

    if (scratch != nullptr) {
        int s_row = (Sk >= 4096) ? 8 : 4;
        const int log_s = __builtin_ctz(s_row);
        const int steps_s1 = steps - log_s;
        const long long chunk = Sk >> log_s;
        int t1 = (int)(chunk >> 1);
        if (t1 > 256) t1 = 256;
        if (t1 < 32) t1 = 32;
        const unsigned int g1 = (unsigned int)(P * (long long)s_row);
        const unsigned int g2 = (unsigned int)((P + 7LL) / 8LL);
        const size_t smem_s1_data = (size_t)chunk * 2 * sizeof(u64);
        #define AMAX_SR_LAUNCH(AM)                                               \
        MASKEDML_MASK_DISPATCH(({                                                \
            const size_t sh1 = smem_s1_data                                      \
                + mask_smem<RNGSEL>::words * sizeof(unsigned int)                \
                + amax_slot_bytes<RNGSEL>(chunk, 1, t1);                         \
            if (sh1 > 48 * 1024)                                                 \
                amax_smem_attr(amax_splitrow_stage1_kernel<AM, RNGSEL, 32>, sh1); \
            amax_splitrow_stage1_kernel<AM, RNGSEL, 32>                          \
                <<<g1, t1, sh1, stream>>>(                                       \
                x, am, scratch, P, Sk, s_row, steps_s1, nbits, rounds,           \
                preshift, hS, Bm, mq, sd, seedp, seed_base);                     \
            const size_t sh2 = mask_smem<RNGSEL>::words * sizeof(unsigned int)   \
                               + (!mask_is_hwfifo<RNGSEL>::value ? 2048 : 0);    \
            amax_splitrow_stage2_kernel<RNGSEL, 32><<<g2, 256, sh2, stream>>>(   \
                scratch, out, P, s_row, steps_s1, steps, nbits, preshift,        \
                sd, seedp, seed_base);                                           \
        }))
        if (am != nullptr) AMAX_SR_LAUNCH(true);
        else               AMAX_SR_LAUNCH(false);
        #undef AMAX_SR_LAUNCH
        return;
    }

    long long words0 = ((Sk >> 1) + lanes - 1) / lanes;
    int W0 = 1;
    while (W0 < words0) W0 <<= 1;
    int R;
    R = W0 <= 128 ? 128 / W0 : 1;
    while ((long long)R * Sk * 16 > 32768) R >>= 1;
    if (R < 1) R = 1;
    int threads = R * W0;
    if (threads > 256) threads = 256;
    long long blocks = (P + R - 1) / R;
    const size_t smem_data = (size_t)R * Sk * 2 * sizeof(u64);

    const bool exact_causal = true;

    const char* hw32k_env = MASKEDML_KNOB_STR_GET(_kn_maskedml_amax_hw32k, "MASKEDML_AMAX_HW32K");
    if (hw32k_env && atoi(hw32k_env) != 0 && lanes == 1 && R == 1 && Sk >= 64 && causal && am == nullptr) {
        MASKEDML_MASK_DISPATCH(({
            const size_t sh32 = (size_t)Sk * sizeof(u64) + mask_smem<RNGSEL>::words * sizeof(unsigned int);
            if (sh32 > 48 * 1024)
                amax_smem_attr(amax_pairwise_32k_kernel<false, true, 1, RNGSEL>, sh32);
            amax_pairwise_32k_kernel<false, true, 1, RNGSEL>
                <<<(unsigned int)P, 256, sh32, stream>>>(
                x, am, out, P, Sk, steps, nbits, rounds, preshift,
                hS, Bm, mq, sd, seedp, seed_base, 0LL, P, exact_causal);
        }));
        return;
    }
    long long row_lo = 0, row_hi = P;
    #define AMAX_LAUNCH(L, AM, RF, FI, CS, NB)                                   \
        MASKEDML_MASK_DISPATCH(({                                                \
            const size_t shmem = smem_data                                       \
                + mask_smem<RNGSEL>::words * sizeof(unsigned int)                \
                + (NB == 32 ? amax_slot_bytes<RNGSEL>(Sk, R, threads) : 0);      \
            if (shmem > 48 * 1024)                                               \
                amax_smem_attr(amax_pairwise_kernel<L, true, AM, true, RF, FI,   \
                                                    CS, RNGSEL, NB>, shmem);     \
            amax_pairwise_kernel<L, true, AM, true, RF, FI, CS, RNGSEL, NB>      \
                <<<(unsigned int)blocks, threads, shmem, stream>>>(              \
                x, am, out, P, Sk, steps, nbits, rounds, preshift, R, W0, hS,    \
                Bm, mq, sd, seedp, seed_base, row_lo, row_hi, exact_causal);     \
        }))
    if (lanes == 8)      AMAX_LAUNCH(8, false, 0, 0, false, 0);
    else if (lanes == 2) AMAX_LAUNCH(2, false, 0, 0, false, 0);
    else {
        #define AMAX_LAUNCH1(AM, CS)                                             \
            do { if (R == 1) AMAX_LAUNCH(1, AM, 1, 0, CS, 32);                   \
                 else        AMAX_LAUNCH(1, AM, 0, 1, CS, 32); } while (0)
        if (am != nullptr) { if (causal) AMAX_LAUNCH1(true, true);  else AMAX_LAUNCH1(true, false); }
        else               { if (causal) AMAX_LAUNCH1(false, true); else AMAX_LAUNCH1(false, false); }
        #undef AMAX_LAUNCH1
    }
    #undef AMAX_LAUNCH
}

MASKEDML_AES_ROOT_DEFINE
