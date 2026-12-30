// Masked AND, carry tree, and conversion from Boolean to arithmetic shares
#pragma once

#include "pini_core.cuh"

namespace maskedml::pini {
// Constants of the carry tree for 8, 16, 32, and 64 bits
static __device__ __constant__ u64 SPK_MASKS[4][6] = {
    {85ULL, 34ULL, 8ULL, 0ULL, 0ULL, 0ULL},
    {21845ULL, 8738ULL, 2056ULL, 128ULL, 0ULL, 0ULL},
    {1431655765ULL, 572662306ULL, 134744072ULL, 8388736ULL, 32768ULL, 0ULL},
    {6148914691236517205ULL, 2459565876494606882ULL, 578721382704613384ULL,
     36029346783166592ULL, 140737488388096ULL, 2147483648ULL},
};

static __device__ __forceinline__ int log_bits_for_nbits(int nbits) {
    return nbits == 64 ? 6 : nbits == 32 ? 5 : nbits == 16 ? 4 : 3;
}

#ifdef MASKEDML_ENABLE_HW_LOWERING
template <int ROUNDS>
static __device__ __forceinline__ Share spk_circuit_hwlower_fixed(
        HwFifoStream* st, Share S, Share P) {
    u64 s0 = S.s0;
    u64 s1 = S.s1;
    u64 p0 = P.s0;
    u64 p1 = P.s1;
    #pragma unroll
    for (int i = 0; i < ROUNDS; ++i) {
        unsigned int rg_hi, rg_lo, rp_hi, rp_lo;
        hwfifo_pop4(st, rg_hi, rg_lo, rp_hi, rp_lo);
        unsigned int s0l, s0h, s1l, s1h, p0l, p0h, p1l, p1h;
        hw64_split(s0, s0l, s0h);
        hw64_split(s1, s1l, s1h);
        hw64_split(p0, p0l, p0h);
        hw64_split(p1, p1l, p1h);
        const u64 ns0 = hw64_maskstep5(s0l, p0h, s0h, p1l, rg_lo);
        const u64 ns1 = hw64_maskstep5(s1l, p1h, s1h, p0l, rg_hi);
        if (i + 1 < ROUNDS) {
            const u64 np0 = hw64_maskstep4(p0l, s0h, p0h, rp_lo);
            const u64 np1 = hw64_maskstep4(p1l, s1h, p1h, rp_hi);
            p0 = np0;
            p1 = np1;
        }
        s0 = ns0;
        s1 = ns1;
    }
    return Share{s0, s1};
}
#endif

template <class RNG>
static __device__ __forceinline__ Share spk_circuit(
        RNG* st, Share S, Share P,
        int const_log_bits, int rounds) {
#ifdef MASKEDML_ENABLE_HW_LOWERING
    if constexpr (std::is_same<RNG, HwFifoStream>::value) {
        (void)const_log_bits;
        if (rounds == 6) return spk_circuit_hwlower_fixed<6>(st, S, P);
        if (rounds == 5) return spk_circuit_hwlower_fixed<5>(st, S, P);
        if (rounds == 4) return spk_circuit_hwlower_fixed<4>(st, S, P);
        if (rounds == 3) return spk_circuit_hwlower_fixed<3>(st, S, P);
        u64 s0 = S.s0;
        u64 s1 = S.s1;
        u64 p0 = P.s0;
        u64 p1 = P.s1;
        for (int i = 0; i < rounds; ++i) {
            unsigned int rg_hi, rg_lo, rp_hi, rp_lo;
            hwfifo_pop4(st, rg_hi, rg_lo, rp_hi, rp_lo);
            unsigned int s0l, s0h, s1l, s1h, p0l, p0h, p1l, p1h;
            hw64_split(s0, s0l, s0h);
            hw64_split(s1, s1l, s1h);
            hw64_split(p0, p0l, p0h);
            hw64_split(p1, p1l, p1h);
            const u64 ns0 = hw64_maskstep5(s0l, p0h, s0h, p1l, rg_lo);
            const u64 ns1 = hw64_maskstep5(s1l, p1h, s1h, p0l, rg_hi);
            if (i + 1 < rounds) {
                const u64 np0 = hw64_maskstep4(p0l, s0h, p0h, rp_lo);
                const u64 np1 = hw64_maskstep4(p1l, s1h, p1h, rp_hi);
                p0 = np0;
                p1 = np1;
            }
            s0 = ns0;
            s1 = ns1;
        }
        return Share{s0, s1};
    }
#endif
    const u64* masks = SPK_MASKS[const_log_bits - 3];
    for (int i = 0; i < rounds; ++i) {
        const u64 in_mask = masks[i];
        const u64 mult = (((u64)1 << ((1 << i) + 1)) - 2);
        const u64 out_mask = in_mask * mult;
        const u64 not_out = ~out_mask;

        Share P0{P.s0 & out_mask, P.s1 & out_mask};
        Share S1{(S.s0 & in_mask) * mult, (S.s1 & in_mask) * mult};
        Share P1{(P.s0 & in_mask) * mult, (P.s1 & in_mask) * mult};
        const Share u0 = pini_and(st, P0, S1);
        const Share u1 = pini_and(st, P0, P1);

        P.s0 &= not_out;
        P.s1 &= not_out;
        S.s0 ^= u0.s0;
        S.s1 ^= u0.s1;
        P.s0 ^= u1.s0;
        P.s1 ^= u1.s1;
    }
    return S;
}

template <class RNG>
static __device__ __forceinline__ Share a2b(
        RNG* st, u64 x0, u64 x1,
        int const_log_bits, int rounds) {
    const u64 r0 = random_u64(st);
    const u64 r1 = random_u64(st);
    const Share a{x0 ^ r0, r0};
    const Share b{x1 ^ r1, r1};
    const Share P{a.s0 ^ b.s0, a.s1 ^ b.s1};
    const Share S = pini_and(st, a, b);
    const Share carry = spk_circuit(st, S, P, const_log_bits, rounds);
    return Share{P.s0 ^ (carry.s0 << 1), P.s1 ^ (carry.s1 << 1)};
}

struct TreeCfg {
    u64 val_mask, sign_mask;
    u64 rev_mask[3];
    u64 fold_lo[6];
    u64 comp_mask[3];
    int rev_sh[3];
    int fold_sh[6];
    int comp_sh[3];
    int n_rev, n_fold, n_comp, l1_span32;
};

static __device__ __constant__ TreeCfg TREE_PLAIN[4] = {
    {0x7FULL, 0x80ULL,
     {0xAULL, 0, 0}, {0xFULL, 0x3ULL, 0x1ULL, 0, 0, 0}, {0, 0, 0},
     {3, 0, 0}, {4, 2, 1, 0, 0, 0}, {0, 0, 0}, 1, 3, 0, 1},
    {0x7FFFULL, 0x8000ULL,
     {0xAAULL, 0xC0CULL, 0}, {0xFFULL, 0xFULL, 0x3ULL, 0x1ULL, 0, 0}, {0, 0, 0},
     {7, 2, 0}, {8, 4, 2, 1, 0, 0}, {0, 0, 0}, 2, 4, 0, 1},
    {0x7FFFFFFFULL, 0x80000000ULL,
     {0xAAAAULL, 0xCC00CCULL, 0},
     {0xFFFFULL, 0xFFULL, 0xFULL, 0x3ULL, 0x1ULL, 0}, {0, 0, 0},
     {15, 6, 0}, {16, 8, 4, 2, 1, 0}, {0, 0, 0}, 2, 5, 0, 1},
    {0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL,
     {0xAAAAAAAAULL, 0xCCCC0000CCCCULL, 0xF000F000F000F0ULL},
     {0xFFFFFFFFULL, 0xFFFFULL, 0xFFULL, 0xFULL, 0x3ULL, 0x1ULL}, {0, 0, 0},
     {31, 14, 4}, {32, 16, 8, 4, 2, 1}, {0, 0, 0}, 3, 6, 0, 1},
};

static __device__ __constant__ TreeCfg TREE_PACK[4] = {
    {0x7F7F7F7F7F7F7F7FULL, 0x8080808080808080ULL,
     {0x0A0A0A0A0A0A0A0AULL, 0, 0},
     {0x0F0F0F0F0F0F0F0FULL, 0x33333333ULL, 0x11111111ULL, 0, 0, 0},
     {0x00FF00FF00FF00FFULL, 0x0000FFFF0000FFFFULL, 0xFFFFFFFFULL},
     {3, 0, 0}, {4, 2, 1, 0, 0, 0}, {4, 8, 16}, 1, 3, 3, 0},
    {0x7FFF7FFF7FFF7FFFULL, 0x8000800080008000ULL,
     {0x00AA00AA00AA00AAULL, 0x0C0C0C0C0C0C0C0CULL, 0},
     {0x00FF00FF00FF00FFULL, 0x0F0F0F0FULL, 0x03030303ULL, 0x01010101ULL, 0, 0},
     {0x0000FFFF0000FFFFULL, 0xFFFFFFFFULL, 0},
     {7, 2, 0}, {8, 4, 2, 1, 0, 0}, {8, 16, 0}, 2, 4, 2, 0},
    {0x7FFFFFFF7FFFFFFFULL, 0x8000000080000000ULL,
     {0x0000AAAA0000AAAAULL, 0x00CC00CC00CC00CCULL, 0},
     {0x0000FFFF0000FFFFULL, 0x00FF00FFULL, 0x000F000FULL, 0x00030003ULL,
      0x00010001ULL, 0},
     {0xFFFFFFFFULL, 0, 0},
     {15, 6, 0}, {16, 8, 4, 2, 1, 0}, {16, 0, 0}, 2, 5, 1, 0},
    {0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL,
     {0xAAAAAAAAULL, 0xCCCC0000CCCCULL, 0xF000F000F000F0ULL},
     {0xFFFFFFFFULL, 0xFFFFULL, 0xFFULL, 0xFULL, 0x3ULL, 0x1ULL}, {0, 0, 0},
     {31, 14, 4}, {32, 16, 8, 4, 2, 1}, {0, 0, 0}, 3, 6, 0, 1},
};

static __device__ __forceinline__ u64 dswap(u64 v, u64 mask, int shift) {
    const u64 t = ((v >> shift) ^ v) & mask;
    return v ^ t ^ (t << shift);
}

#ifdef MASKEDML_ENABLE_HW_LOWERING
template <int N_FOLD, bool L1_SPAN32>
static __device__ __forceinline__ Share msb_tree_hwlower_fixed(
        HwFifoStream* st, u64 x0, u64 x1,
        u64* psign0, u64* psign1) {
    u64 p0 = x0;
    u64 p1 = x1;
    *psign0 = p0;
    *psign1 = p1;

    unsigned int rl_hi, rl_lo;
    if (L1_SPAN32 && N_FOLD < 6) {
        rl_lo = curand(st);
        rl_hi = rl_lo;
    } else {
        hwfifo_pop2(st, rl_hi, rl_lo);
    }
    unsigned int x0l, x0h, x1l, x1h;
    hw64_split(x0, x0l, x0h);
    hw64_split(x1, x1l, x1h);
    u64 g0 = hw64_maskand5(x0l, x1l, x0h, x1h, rl_lo);
    u64 g1 = hw64_maskand5(x1l, x1h, x1h, x1l, rl_hi);

    #pragma unroll
    for (int lvl = 0; lvl < N_FOLD; ++lvl) {
        const bool span32 = (lvl == 0) ? L1_SPAN32 : true;
        unsigned int rg_a, rg_b;
        if (span32) {
            rg_a = curand(st);
            rg_b = rg_a;
        } else {
            hwfifo_pop2(st, rg_a, rg_b);
        }
        unsigned int g0l, g0h, g1l, g1h, p0l, p0h, p1l, p1h;
        hw64_split(g0, g0l, g0h);
        hw64_split(g1, g1l, g1h);
        hw64_split(p0, p0l, p0h);
        hw64_split(p1, p1l, p1h);
        const u64 ng0 = hw64_maskstep5(g0l, p0h, g0h, p1l, rg_a);
        const u64 ng1 = hw64_maskstep5(g1l, p1h, g1h, p0l, rg_b);
        if (lvl + 1 < N_FOLD) {
            unsigned int rp_a, rp_b;
            if (span32) {
                rp_a = curand(st);
                rp_b = rp_a;
            } else {
                hwfifo_pop2(st, rp_a, rp_b);
            }
            const u64 np0 = hw64_maskstep4(p0l, g0h, p0h, rp_a);
            const u64 np1 = hw64_maskstep4(p1l, g1h, p1h, rp_b);
            p0 = np0;
            p1 = np1;
        }
        g0 = ng0;
        g1 = ng1;
    }
    return Share{g0 ^ (g0 >> 32), g1 ^ (g1 >> 32)};
}

template <bool COMPRESS>
static __device__ __forceinline__ Share msb_tree_hwlower_dispatch(
        HwFifoStream* st, u64 x0, u64 x1, int n_fold,
        u64* psign0, u64* psign1) {
    if (n_fold == 6) {
        return msb_tree_hwlower_fixed<6, true>(st, x0, x1, psign0, psign1);
    }
    if constexpr (!COMPRESS) {
        if (n_fold == 5) return msb_tree_hwlower_fixed<5, true>(st, x0, x1, psign0, psign1);
        if (n_fold == 4) return msb_tree_hwlower_fixed<4, true>(st, x0, x1, psign0, psign1);
        return msb_tree_hwlower_fixed<3, true>(st, x0, x1, psign0, psign1);
    } else {
        if (n_fold == 5) return msb_tree_hwlower_fixed<5, false>(st, x0, x1, psign0, psign1);
        if (n_fold == 4) return msb_tree_hwlower_fixed<4, false>(st, x0, x1, psign0, psign1);
        return msb_tree_hwlower_fixed<3, false>(st, x0, x1, psign0, psign1);
    }
}
#endif

template <bool COMPRESS, class RNG>
static __device__ __forceinline__ Share msb_tree(
        RNG* st, u64 x0, u64 x1, const TreeCfg& C,
        u64* psign0, u64* psign1) {
#ifdef MASKEDML_ENABLE_HW_LOWERING
    if constexpr (std::is_same<RNG, HwFifoStream>::value) {
        return msb_tree_hwlower_dispatch<COMPRESS>(st, x0, x1, C.n_fold, psign0, psign1);
    }
#endif
    const u64 r0 = tree_rnd(st, false);
    const u64 r1 = tree_rnd(st, false);
    const Share a{x0 ^ r0, r0};
    const Share b{x1 ^ r1, r1};
    Share G = pini_and(st, a, b);
    Share P{a.s0 ^ b.s0, a.s1 ^ b.s1};
    *psign0 = P.s0 & C.sign_mask;
    *psign1 = P.s1 & C.sign_mask;
    G.s0 &= C.val_mask;
    G.s1 &= C.val_mask;
    P.s0 &= C.val_mask;
    P.s1 &= C.val_mask;
    P.s0 |= C.sign_mask;

    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        if (k < C.n_rev) {
            const u64 mask = C.rev_mask[k];
            const int shift = C.rev_sh[k];
            G.s0 = dswap(G.s0, mask, shift);
            G.s1 = dswap(G.s1, mask, shift);
            P.s0 = dswap(P.s0, mask, shift);
            P.s1 = dswap(P.s1, mask, shift);
        }
    }

    {
        const int shift = C.fold_sh[0];
        const u64 low = C.fold_lo[0];
        const bool span32 = C.l1_span32 != 0;
        const Share Glo{G.s0 & low, G.s1 & low};
        const Share Phi{(P.s0 >> shift) & low, (P.s1 >> shift) & low};
        const Share Plo{P.s0 & low, P.s1 & low};
        const u64 Ghi0 = (G.s0 >> shift) & low;
        const u64 Ghi1 = (G.s1 >> shift) & low;
        const Share t = pini_and_span(st, Phi, Glo, span32);
        G.s0 = Ghi0 ^ t.s0;
        G.s1 = Ghi1 ^ t.s1;
        if (C.n_fold > 1) P = pini_and_span(st, Phi, Plo, span32);
    }

    if constexpr (COMPRESS) {
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            if (k < C.n_comp) {
                const int shift = C.comp_sh[k];
                const u64 mask = C.comp_mask[k];
                G.s0 = (G.s0 ^ (G.s0 >> shift)) & mask;
                G.s1 = (G.s1 ^ (G.s1 >> shift)) & mask;
                P.s0 = (P.s0 ^ (P.s0 >> shift)) & mask;
                P.s1 = (P.s1 ^ (P.s1 >> shift)) & mask;
            }
        }
    }

    #pragma unroll
    for (int level = 1; level < 6; ++level) {
        if (level < C.n_fold) {
            const int shift = C.fold_sh[level];
            const u64 low = C.fold_lo[level];
            const Share Glo{G.s0 & low, G.s1 & low};
            const Share Phi{(P.s0 >> shift) & low, (P.s1 >> shift) & low};
            const u64 Ghi0 = (G.s0 >> shift) & low;
            const u64 Ghi1 = (G.s1 >> shift) & low;
            const Share t = pini_and_span(st, Phi, Glo, true);
            if (level + 1 < C.n_fold) {
                const Share Plo{P.s0 & low, P.s1 & low};
                P = pini_and_span(st, Phi, Plo, true);
            }
            G.s0 = Ghi0 ^ t.s0;
            G.s1 = Ghi1 ^ t.s1;
        }
    }
    return G;
}

template <bool COMPRESS, class RNG>
static __device__ __forceinline__ Share msb_tree_for_logbits(
        RNG* st, u64 x0, u64 x1, int log_bits,
        u64* psign0, u64* psign1) {
#ifdef MASKEDML_ENABLE_HW_LOWERING
    if constexpr (std::is_same<RNG, HwFifoStream>::value) {
        return msb_tree_hwlower_dispatch<COMPRESS>(st, x0, x1, log_bits, psign0, psign1);
    }
#endif
    return msb_tree<COMPRESS>(
        st, x0, x1,
        COMPRESS ? TREE_PACK[log_bits - 3] : TREE_PLAIN[log_bits - 3],
        psign0, psign1);
}

template <int LOG_BITS>
static __device__ __forceinline__ constexpr TreeCfg philox_tree_cfg() {
    if constexpr (LOG_BITS == 3) {
        return TreeCfg{0x7F7F7F7F7F7F7F7FULL, 0x8080808080808080ULL,
            {0x0A0A0A0A0A0A0A0AULL, 0, 0},
            {0x0F0F0F0F0F0F0F0FULL, 0x33333333ULL, 0x11111111ULL, 0, 0, 0},
            {0x00FF00FF00FF00FFULL, 0x0000FFFF0000FFFFULL, 0xFFFFFFFFULL},
            {3, 0, 0}, {4, 2, 1, 0, 0, 0}, {4, 8, 16}, 1, 3, 3, 0};
    } else if constexpr (LOG_BITS == 4) {
        return TreeCfg{0x7FFF7FFF7FFF7FFFULL, 0x8000800080008000ULL,
            {0x00AA00AA00AA00AAULL, 0x0C0C0C0C0C0C0C0CULL, 0},
            {0x00FF00FF00FF00FFULL, 0x0F0F0F0FULL, 0x03030303ULL, 0x01010101ULL, 0, 0},
            {0x0000FFFF0000FFFFULL, 0xFFFFFFFFULL, 0},
            {7, 2, 0}, {8, 4, 2, 1, 0, 0}, {8, 16, 0}, 2, 4, 2, 0};
    } else if constexpr (LOG_BITS == 5) {
        return TreeCfg{0x7FFFFFFF7FFFFFFFULL, 0x8000000080000000ULL,
            {0x0000AAAA0000AAAAULL, 0x00CC00CC00CC00CCULL, 0},
            {0x0000FFFF0000FFFFULL, 0x00FF00FFULL, 0x000F000FULL, 0x00030003ULL,
             0x00010001ULL, 0},
            {0xFFFFFFFFULL, 0, 0},
            {15, 6, 0}, {16, 8, 4, 2, 1, 0}, {16, 0, 0}, 2, 5, 1, 0};
    } else {
        return TreeCfg{0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL,
            {0xAAAAAAAAULL, 0xCCCC0000CCCCULL, 0xF000F000F000F0ULL},
            {0xFFFFFFFFULL, 0xFFFFULL, 0xFFULL, 0xFULL, 0x3ULL, 0x1ULL}, {0, 0, 0},
            {31, 14, 4}, {32, 16, 8, 4, 2, 1}, {0, 0, 0}, 3, 6, 0, 1};
    }
}

template <int LOG_BITS, class RNG>
static __device__ __forceinline__ Share msb_tree_philox_fixed(
        RNG* st, u64 x0, u64 x1,
        u64* psign0, u64* psign1) {
    constexpr TreeCfg C = philox_tree_cfg<LOG_BITS>();
    const u64 r0 = tree_rnd(st, false);
    const u64 r1 = tree_rnd(st, false);
    const Share a{x0 ^ r0, r0};
    const Share b{x1 ^ r1, r1};
    Share G = pini_and(st, a, b);
    Share P{a.s0 ^ b.s0, a.s1 ^ b.s1};
    *psign0 = P.s0 & C.sign_mask;
    *psign1 = P.s1 & C.sign_mask;
    G.s0 &= C.val_mask;
    G.s1 &= C.val_mask;
    P.s0 &= C.val_mask;
    P.s1 &= C.val_mask;
    P.s0 |= C.sign_mask;

    if constexpr (C.n_rev > 0) {
        G.s0 = dswap(G.s0, C.rev_mask[0], C.rev_sh[0]);
        G.s1 = dswap(G.s1, C.rev_mask[0], C.rev_sh[0]);
        P.s0 = dswap(P.s0, C.rev_mask[0], C.rev_sh[0]);
        P.s1 = dswap(P.s1, C.rev_mask[0], C.rev_sh[0]);
    }
    if constexpr (C.n_rev > 1) {
        G.s0 = dswap(G.s0, C.rev_mask[1], C.rev_sh[1]);
        G.s1 = dswap(G.s1, C.rev_mask[1], C.rev_sh[1]);
        P.s0 = dswap(P.s0, C.rev_mask[1], C.rev_sh[1]);
        P.s1 = dswap(P.s1, C.rev_mask[1], C.rev_sh[1]);
    }
    if constexpr (C.n_rev > 2) {
        G.s0 = dswap(G.s0, C.rev_mask[2], C.rev_sh[2]);
        G.s1 = dswap(G.s1, C.rev_mask[2], C.rev_sh[2]);
        P.s0 = dswap(P.s0, C.rev_mask[2], C.rev_sh[2]);
        P.s1 = dswap(P.s1, C.rev_mask[2], C.rev_sh[2]);
    }

    {
        constexpr int shift = C.fold_sh[0];
        constexpr u64 low = C.fold_lo[0];
        constexpr bool span32 = (C.l1_span32 != 0);
        const Share Glo{G.s0 & low, G.s1 & low};
        const Share Phi{(P.s0 >> shift) & low, (P.s1 >> shift) & low};
        const Share Plo{P.s0 & low, P.s1 & low};
        const u64 Ghi0 = (G.s0 >> shift) & low;
        const u64 Ghi1 = (G.s1 >> shift) & low;
        const Share t = pini_and_span(st, Phi, Glo, span32);
        G.s0 = Ghi0 ^ t.s0;
        G.s1 = Ghi1 ^ t.s1;
        if constexpr (C.n_fold > 1) P = pini_and_span(st, Phi, Plo, span32);
    }

    if constexpr (C.n_comp > 0) {
        G.s0 = (G.s0 ^ (G.s0 >> C.comp_sh[0])) & C.comp_mask[0];
        G.s1 = (G.s1 ^ (G.s1 >> C.comp_sh[0])) & C.comp_mask[0];
        P.s0 = (P.s0 ^ (P.s0 >> C.comp_sh[0])) & C.comp_mask[0];
        P.s1 = (P.s1 ^ (P.s1 >> C.comp_sh[0])) & C.comp_mask[0];
    }
    if constexpr (C.n_comp > 1) {
        G.s0 = (G.s0 ^ (G.s0 >> C.comp_sh[1])) & C.comp_mask[1];
        G.s1 = (G.s1 ^ (G.s1 >> C.comp_sh[1])) & C.comp_mask[1];
        P.s0 = (P.s0 ^ (P.s0 >> C.comp_sh[1])) & C.comp_mask[1];
        P.s1 = (P.s1 ^ (P.s1 >> C.comp_sh[1])) & C.comp_mask[1];
    }
    if constexpr (C.n_comp > 2) {
        G.s0 = (G.s0 ^ (G.s0 >> C.comp_sh[2])) & C.comp_mask[2];
        G.s1 = (G.s1 ^ (G.s1 >> C.comp_sh[2])) & C.comp_mask[2];
        P.s0 = (P.s0 ^ (P.s0 >> C.comp_sh[2])) & C.comp_mask[2];
        P.s1 = (P.s1 ^ (P.s1 >> C.comp_sh[2])) & C.comp_mask[2];
    }

    #pragma unroll
    for (int level = 1; level < C.n_fold; ++level) {
        const int shift = C.fold_sh[level];
        const u64 low = C.fold_lo[level];
        const Share Glo{G.s0 & low, G.s1 & low};
        const Share Phi{(P.s0 >> shift) & low, (P.s1 >> shift) & low};
        const u64 Ghi0 = (G.s0 >> shift) & low;
        const u64 Ghi1 = (G.s1 >> shift) & low;
        const Share t = pini_and_span(st, Phi, Glo, true);
        if (level + 1 < C.n_fold) {
            const Share Plo{P.s0 & low, P.s1 & low};
            P = pini_and_span(st, Phi, Plo, true);
        }
        G.s0 = Ghi0 ^ t.s0;
        G.s1 = Ghi1 ^ t.s1;
    }
    return G;
}

}  // namespace maskedml::pini
