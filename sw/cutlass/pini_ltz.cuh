// Sign bit of a masked value
#pragma once

#include "pini_binary.cuh"
#include "mask_stream.cuh"
#include "pini_short.cuh"

namespace maskedml::pini {
#ifdef MASKEDML_ENABLE_HW_LOWERING
template <class RNG>
static __device__ __forceinline__ void ltz1_plain_tree(
        const MaskBlock<RNG>& mblk,
        u64 v0, u64 v1, int nbits, u64 seed, long long element,
        u64* m0, u64* m1) {
    RNG st;
    mask_init(&st, mblk, seed, (u64)element, 0);
    const int log_bits = log_bits_for_nbits(nbits);
    u64 ps0, ps1;
    const Share G = msb_tree_for_logbits<false>(&st, v0, v1, log_bits, &ps0, &ps1);
    const int sign = nbits - 1;
    const u64 s0 = (G.s0 ^ (ps0 >> sign)) & 1ULL;
    const u64 s1 = (G.s1 ^ (ps1 >> sign)) & 1ULL;
    const u64 rbits = (u64)curand(&st);
    const u64 rrbbits = mask_hw_lowered<RNG>::value ? rbits >> 1 : (u64)curand(&st);   // both bits of one word
    const u64 rr = random_u64(&st);
    const Share out = b2a_lane_rng<RNG>(rbits & 1ULL, rrbbits & 1ULL, rr, s0, s1);
    *m0 = out.s0;
    *m1 = out.s1;
}
#endif

template <int LANES, class RNG>
static __device__ __forceinline__ void ltz_packed_tree(
        const MaskBlock<RNG>& mblk,
        const u64* v0, const u64* v1, int nbits, u64 seed, long long word,
        u64* m0, u64* m1) {
    const u64 lane_mask = nbits == 64 ? ~0ULL : (((u64)1 << nbits) - 1);
    u64 p0 = 0;
    u64 p1 = 0;
    #pragma unroll
    for (int lane = 0; lane < LANES; ++lane) {
        p0 |= (v0[lane] & lane_mask) << (nbits * lane);
        p1 |= (v1[lane] & lane_mask) << (nbits * lane);
    }
    RNG st;
    mask_init(&st, mblk, seed, (u64)word, 0);
    const int log_bits = log_bits_for_nbits(nbits);
    u64 ps0, ps1;
#ifdef MASKEDML_ENABLE_HW_LOWERING
    const Share G = msb_tree_for_logbits<true>(&st, p0, p1, log_bits, &ps0, &ps1);
#else
    const Share G = msb_tree<true>(
        &st, p0, p1, TREE_PACK[log_bits - 3], &ps0, &ps1);
#endif
    const u64 rbits = (u64)curand(&st);
    const u64 rrbbits = mask_hw_lowered<RNG>::value ? rbits >> LANES : (u64)curand(&st);
    const int half = nbits >> 1;
    #pragma unroll
    for (int lane = 0; lane < LANES; ++lane) {
        const u64 rr = random_u64(&st);
        const u64 s0 = ((G.s0 >> (lane * half)) ^
                        (ps0 >> (nbits * lane + nbits - 1))) & 1ULL;
        const u64 s1 = ((G.s1 >> (lane * half)) ^
                        (ps1 >> (nbits * lane + nbits - 1))) & 1ULL;
#ifdef MASKEDML_ENABLE_HW_LOWERING
        const Share out = b2a_lane_rng<RNG>(
            (rbits >> lane) & 1ULL, (rrbbits >> lane) & 1ULL, rr, s0, s1);
#else
        const Share out = b2a_lane(
            (rbits >> lane) & 1ULL, (rrbbits >> lane) & 1ULL, rr, s0, s1);
#endif
        m0[lane] = out.s0;
        m1[lane] = out.s1;
    }
}

template <int NBITS> struct ltz_words {
    static_assert(NBITS == 8 || NBITS == 16 || NBITS == 32 || NBITS == 64, "8, 16, 32 or 64 bits");
    static const int value = NBITS == 64 ? 8 : NBITS == 32 ? 5 : NBITS == 16 ? 4 : 3;
};
template <int NBITS, class S>
static __device__ __forceinline__ Share ltz_st(S* st, u64 v0, u64 v1) {
#ifdef MASKEDML_ENABLE_HW_LOWERING
    if constexpr (mask_hw_lowered<S>::value) {
        constexpr int LOGB = NBITS == 64 ? 6 : NBITS == 32 ? 5 : NBITS == 16 ? 4 : 3;
        u64 ps0, ps1;
        const Share G = msb_tree_for_logbits<false>(st, v0, v1, LOGB, &ps0, &ps1);
        const u64 s0 = (G.s0 ^ (ps0 >> (NBITS - 1))) & 1ULL;
        const u64 s1 = (G.s1 ^ (ps1 >> (NBITS - 1))) & 1ULL;
        const u64 rw = (u64)curand(st);                     // both bits of the conversion
        const u64 rr = random_u64(st);
        return b2a_lane_rng<S>(rw & 1ULL, (rw >> 1) & 1ULL, rr, s0, s1);
    } else
#endif
    {
        RegStream<ltz_words<NBITS>::value> ws;
#pragma unroll
        for (int j = 0; j < ltz_words<NBITS>::value; ++j) ws.w[j] = curand(st);
        maskedml::pshort::Share64 o;
        if constexpr (NBITS == 64) o = maskedml::pshort::ltz64(ws, v0, v1);
        else if constexpr (NBITS == 32) o = maskedml::pshort::ltz32(ws, v0, v1);
        else if constexpr (NBITS == 16) o = maskedml::pshort::ltz16(ws, v0, v1);
        else o = maskedml::pshort::ltz8(ws, v0, v1);
        return Share{o.s0, o.s1};
    }
}

// LANES values of NBITS bits each
template <int LANES, int NBITS> struct ltz_lanes_words {
    static const int per_reg = NBITS == 8 ? 4 : NBITS == 16 ? 2 : 1;
    static const int value = NBITS == 32 ? 5 * LANES
        : (LANES / per_reg) * (3 + 2 * per_reg) + (LANES % per_reg ? (LANES % per_reg == 1 ? ltz_words<NBITS>::value : 3 + 2 * (LANES % per_reg)) : 0);
};
template <int LANES, int NBITS, class S>
static __device__ __forceinline__ void ltz_lanes_st(S* st, const u64* v0, const u64* v1, u64* m0, u64* m1) {
    static_assert(NBITS == 8 || NBITS == 16 || NBITS == 32, "8, 16 or 32 bits");
#ifdef MASKEDML_ENABLE_HW_LOWERING
    if constexpr (mask_hw_lowered<S>::value) {
        static_assert(LANES * NBITS <= 64, "the lanes of one 64-bit tree");
        constexpr int LOGB = NBITS == 32 ? 5 : NBITS == 16 ? 4 : 3;
        constexpr u64 LANE = (1ULL << NBITS) - 1;
        u64 p0 = 0, p1 = 0;
#pragma unroll
        for (int l = 0; l < LANES; ++l) {
            p0 |= (v0[l] & LANE) << (NBITS * l);
            p1 |= (v1[l] & LANE) << (NBITS * l);
        }
        u64 ps0, ps1;
        const Share G = msb_tree_for_logbits<true>(st, p0, p1, LOGB, &ps0, &ps1);
        const u64 rw = (u64)curand(st);                     // two mask bits per lane
        const u64 rbits = rw, rrbbits = rw >> LANES;
#pragma unroll
        for (int l = 0; l < LANES; ++l) {
            const u64 rr = random_u64(st);
            const u64 s0 = ((G.s0 >> (l * (NBITS / 2))) ^ (ps0 >> (NBITS * l + NBITS - 1))) & 1ULL;
            const u64 s1 = ((G.s1 >> (l * (NBITS / 2))) ^ (ps1 >> (NBITS * l + NBITS - 1))) & 1ULL;
            const Share o = b2a_lane_rng<S>((rbits >> l) & 1ULL, (rrbbits >> l) & 1ULL, rr, s0, s1);
            m0[l] = o.s0;
            m1[l] = o.s1;
        }
    } else
#endif
    {
        constexpr int R = ltz_lanes_words<LANES, NBITS>::per_reg;
#pragma unroll
        for (int l = 0; l < LANES; l += R) {
            const int n = LANES - l < R ? LANES - l : R;
            if (R == 1 || n == 1) {
                const Share o = ltz_st<NBITS>(st, v0[l], v1[l]);
                m0[l] = o.s0;
                m1[l] = o.s1;
                continue;
            }
            unsigned int x0 = 0, x1 = 0, w[3];
#pragma unroll
            for (int j = 0; j < R; ++j)
                if (j < n) {
                    x0 |= ((unsigned int)v0[l + j] & ((1u << (32 / R)) - 1u)) << (j * (32 / R));
                    x1 |= ((unsigned int)v1[l + j] & ((1u << (32 / R)) - 1u)) << (j * (32 / R));
                }
#pragma unroll
            for (int j = 0; j < 3; ++j) w[j] = curand(st);
            const maskedml::pshort::Signs<unsigned int> g = maskedml::pshort::lane_signs<NBITS == 32 ? 16 : NBITS>(x0, x1, w[0], w[1], w[2]);
            const unsigned int z = maskedml::pshort::open_bits(g.s, g.rb, g.rrb);
#pragma unroll
            for (int j = 0; j < R; ++j)
                if (j < n) {
                    const u64 rr = random_u64(st);
                    const maskedml::pshort::Share64 o =
                        maskedml::pshort::bit_to_arith((z >> (j * (32 / R))) & 1u, (g.rb >> (j * (32 / R))) & 1u, rr);
                    m0[l + j] = o.s0;
                    m1[l + j] = o.s1;
                }
        }
    }
}

}  // namespace maskedml::pini
