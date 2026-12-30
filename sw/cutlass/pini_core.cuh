// Masked multiplication
#pragma once

#include <curand_kernel.h>
#include "aes_ctr.cuh"
#include "philox_ctr.cuh"
#ifdef MASKEDML_ENABLE_HW_LOWERING
#include "mask_stream.cuh"
#endif

namespace maskedml::pini {
using u64 = unsigned long long;

static __device__ __forceinline__ u64 pini_pin_bar_u64(u64 x) {
    unsigned int xl = (unsigned int)x, xh = (unsigned int)(x >> 32);
    unsigned int rl, rh;
    asm volatile("prmt.b32 %0, %2, 0, 0x3210;\n\tprmt.b32 %1, %3, 0, 0x3210;"
                 : "=r"(rl), "=r"(rh) : "r"(xl), "r"(xh));
    return ((u64)rh << 32) | (u64)rl;
}

static __device__ __forceinline__ u64 pini_add_pin(u64 a, u64 b) {
    u64 out;
    asm volatile("add.u64 %0, %1, %2;" : "=l"(out) : "l"(a), "l"(b));
    return out;
}

static __device__ __forceinline__ u64 pini_sub_pin(u64 a, u64 b) {
    u64 out;
    asm volatile("sub.u64 %0, %1, %2;" : "=l"(out) : "l"(a), "l"(b));
    return out;
}

struct Share {
    u64 s0;
    u64 s1;
};

template <class RNG>
static __device__ __forceinline__ u64 random_u64(
        RNG* st) {
    return ((u64)curand(st) << 32) | curand(st);
}

static __device__ __forceinline__ u64 pini_xor_opaque(u64 a, u64 b) {
    u64 out;
    asm("xor.b64 %0, %1, %2;" : "=l"(out) : "l"(a), "l"(b));
    return out;
}

template <class RNG>
static __device__ __forceinline__ Share pini_and(
        RNG* st, const Share& x, const Share& y) {
#ifdef MASKEDML_ENABLE_HW_LOWERING
    if constexpr (std::is_same<RNG, HwFifoStream>::value) {
        unsigned int r_hi, r_lo;
        hwfifo_pop2(st, r_hi, r_lo);
        unsigned int x0l, x0h, x1l, x1h, y0l, y0h, y1l, y1h;
        hw64_split(x.s0, x0l, x0h);
        hw64_split(x.s1, x1l, x1h);
        hw64_split(y.s0, y0l, y0h);
        hw64_split(y.s1, y1l, y1h);
        const u64 o0 = hw64_maskand5(x0l, y0l, x0h, y1h, r_lo);
        const u64 o1 = hw64_maskand5(x1l, y1l, x1h, y0h, r_hi);
        return Share{o0, o1};
    }
#endif
    const u64 r = random_u64(st);
    const u64 t01 = y.s1 ^ r;
    const u64 t10 = y.s0 ^ r;
    Share out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1100
    out.s0 = (x.s0 & y.s0) ^ (~x.s0 & r) ^ (t01 & x.s0);
    out.s1 = (x.s1 & y.s1) ^ (~x.s1 & r) ^ (t10 & x.s1);
#else
    out.s0 = pini_xor_opaque(pini_xor_opaque(~x.s0 & r, t01 & x.s0), x.s0 & y.s0);
    out.s1 = pini_xor_opaque(pini_xor_opaque(~x.s1 & r, t10 & x.s1), x.s1 & y.s1);
#endif
    return out;
}

template <class RNG>
static __device__ __forceinline__ u64 tree_rnd(
        RNG* st, bool span32) {
    return span32 ? (u64)curand(st) : random_u64(st);
}

template <class RNG>
static __device__ __forceinline__ Share pini_and_span(
        RNG* st, const Share& x, const Share& y,
        bool span32) {
#ifdef MASKEDML_ENABLE_HW_LOWERING
    if constexpr (std::is_same<RNG, HwFifoStream>::value) {
        if (span32) {
            const unsigned int r_a = curand(st);
            const unsigned int x0l = (unsigned int)x.s0;
            const unsigned int x1l = (unsigned int)x.s1;
            const unsigned int y0l = (unsigned int)y.s0;
            const unsigned int y1l = (unsigned int)y.s1;
            const u64 o0 = hw64_maskand4(x0l, y0l, y1l, r_a);
            const u64 o1 = hw64_maskand4(x1l, y1l, y0l, r_a);
            return Share{o0, o1};
        } else {
            unsigned int r_hi, r_lo;
            hwfifo_pop2(st, r_hi, r_lo);
            unsigned int x0l, x0h, x1l, x1h, y0l, y0h, y1l, y1h;
            hw64_split(x.s0, x0l, x0h);
            hw64_split(x.s1, x1l, x1h);
            hw64_split(y.s0, y0l, y0h);
            hw64_split(y.s1, y1l, y1h);
            const u64 o0 = hw64_maskand5(x0l, y0l, x0h, y1h, r_lo);
            const u64 o1 = hw64_maskand5(x1l, y1l, x1h, y0h, r_hi);
            return Share{o0, o1};
        }
    }
#endif
    const u64 r = tree_rnd(st, span32);
    const u64 t01 = y.s1 ^ r;
    const u64 t10 = y.s0 ^ r;
    Share out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1100
    out.s0 = (x.s0 & y.s0) ^ (~x.s0 & r) ^ (t01 & x.s0);
    out.s1 = (x.s1 & y.s1) ^ (~x.s1 & r) ^ (t10 & x.s1);
#else
    out.s0 = pini_xor_opaque(pini_xor_opaque(~x.s0 & r, t01 & x.s0), x.s0 & y.s0);
    out.s1 = pini_xor_opaque(pini_xor_opaque(~x.s1 & r, t10 & x.s1), x.s1 & y.s1);
#endif
    return out;
}

template <class RNG>
static __device__ __forceinline__ void pini_mul1(
        RNG* st, u64 x0, u64 x1, u64 y0, u64 y1,
        u64* o0, u64* o1) {
#ifdef MASKEDML_ENABLE_HW_LOWERING
    if constexpr (std::is_same<RNG, HwFifoStream>::value) {
        unsigned int r_hi, r_lo;
        hwfifo_pop2(st, r_hi, r_lo);
        unsigned int x0l, x0h, x1l, x1h, y0l, y0h, y1l, y1h;
        hw64_split(x0, x0l, x0h);
        hw64_split(x1, x1l, x1h);
        hw64_split(y0, y0l, y0h);
        hw64_split(y1, y1l, y1h);
        *o0 = hw64_maskmul5(x0l, y0l, x0h, y1h, r_lo);
        *o1 = hw64_maskmul5(x1l, y1l, x1h, y0h, r_hi);
        return;
    }
#endif
    const u64 r   = random_u64(st);
    const u64 yp0 = pini_pin_bar_u64(pini_add_pin(y0, r));
    const u64 yp1 = pini_pin_bar_u64(pini_sub_pin(y1, r));
    const u64 p0  = pini_pin_bar_u64(pini_add_pin(x0 * yp0, r));
    const u64 p1  = pini_pin_bar_u64(pini_sub_pin(x1 * yp1, r));
    const u64 m01 = pini_pin_bar_u64(x0 * yp1);
    const u64 m10 = pini_pin_bar_u64(x1 * yp0);
    *o0 = pini_add_pin(p0, m01);
    *o1 = pini_add_pin(p1, m10);
}

// Multiplication with a given mask
static __device__ __forceinline__ void pini_mul1_r(
        u64 r, u64 x0, u64 x1, u64 y0, u64 y1, u64* o0, u64* o1) {
    const u64 yp0 = pini_pin_bar_u64(pini_add_pin(y0, r));
    const u64 yp1 = pini_pin_bar_u64(pini_sub_pin(y1, r));
    const u64 p0  = pini_pin_bar_u64(pini_add_pin(x0 * yp0, r));
    const u64 p1  = pini_pin_bar_u64(pini_sub_pin(x1 * yp1, r));
    const u64 m01 = pini_pin_bar_u64(x0 * yp1);
    const u64 m10 = pini_pin_bar_u64(x1 * yp0);
    *o0 = pini_add_pin(p0, m01);
    *o1 = pini_add_pin(p1, m10);
}

static __device__ __forceinline__ u64 pini_sub_opaque(u64 a, u64 b) {
    u64 out;
    asm("sub.u64 %0, %1, %2;" : "=l"(out) : "l"(a), "l"(b));
    return out;
}

static __device__ __forceinline__ Share b2a_lane(
        u64 rbit, u64 rrbbit, u64 rr, u64 xs0, u64 xs1) {
    const u64 rA0 = rbit - rr;
    const u64 rA1 = rr;
    const u64 rB0 = pini_xor_opaque(rbit, rrbbit);
    const u64 rB1 = rrbbit;
    const u64 m0 = pini_xor_opaque(xs0, rB0);
    const u64 m1 = pini_xor_opaque(xs1, rB1);
    const u64 z = m0 ^ m1;
    const u64 one_minus_2z = 1ULL - 2ULL * z;
    Share out;
    out.s0 = rA0 * one_minus_2z + z;
    out.s1 = rA1 * one_minus_2z;
    return out;
}

static __device__ __forceinline__ Share b2a_lane_fast(
        u64 rbit, u64 rrbbit, u64 rr, u64 xs0, u64 xs1) {
    const u64 rA0 = rbit - rr;
    const u64 rB0 = pini_xor_opaque(rbit, rrbbit);
    const u64 m0  = pini_xor_opaque(xs0, rB0);
    const u64 m1  = pini_xor_opaque(xs1, rrbbit);
    const u64 z   = m0 ^ m1;
    Share out;
    out.s0 = z ? (1ULL - rA0) : rA0;
    out.s1 = z ? (0ULL - rr)  : rr;
    return out;
}

#ifdef MASKEDML_ENABLE_HW_LOWERING
template <class RNG>
static __device__ __forceinline__ Share b2a_lane_rng(
        u64 rbit, u64 rrbbit, u64 rr, u64 xs0, u64 xs1) {
    if constexpr (std::is_same<RNG, HwFifoStream>::value) {
        unsigned int rr_lo, rr_hi;
        hw64_split(rr, rr_lo, rr_hi);
        const unsigned int rb = (unsigned int)rbit;
        const unsigned int rrb = (unsigned int)rrbbit;
        const unsigned int xs0l = (unsigned int)xs0;
        const unsigned int xs1l = (unsigned int)xs1;
        const u64 o0 = hw64_b2a4(xs0l, rrb, rb, rr_lo);
        const u64 o1 = hw64_b2a4(xs1l, rb, rrb, rr_hi);
        return Share{o0, o1};
    } else {
        return b2a_lane(rbit, rrbbit, rr, xs0, xs1);
    }
}
#endif

template <class RNG>
static __device__ __forceinline__ void word_b2a(
        RNG* st, u64 sc0, u64 sc1,
        u64* o0, u64* o1) {
    const u64 rho = random_u64(st);
    const u64 gam = random_u64(st);
    const u64 a   = pini_xor_opaque(sc0, rho);
    const u64 b   = pini_xor_opaque(sc1, rho);
    const u64 t1  = pini_xor_opaque(a, gam);
    const u64 t2  = pini_sub_opaque(t1, gam);
    const u64 t3  = pini_xor_opaque(t2, a);
    const u64 g2  = pini_xor_opaque(gam, b);
    const u64 a1  = pini_xor_opaque(a, g2);
    const u64 a2  = pini_sub_opaque(a1, g2);
    *o0 = pini_xor_opaque(a2, t3);
    *o1 = b;
}

}  // namespace maskedml::pini
