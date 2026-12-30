// Prior truncation gadgets for Table 2:
//   - Goubin 2001 A2B and B2A (used with Brosch et al. A2B -> shift -> B2A)
//   - Coron et al. 2015 Alg. 5 Kogge-Stone A2B (with Goubin B2A)
//   - Athanasiou et al. share-local truncation
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace prior_trunc {

using u32 = unsigned int;
using u64 = unsigned long long;

// Opaque single-instruction PTX barriers prevent nvcc/ptxas from recombining shares.
__device__ __forceinline__ u64 op_xor(u64 a, u64 b) {
    u64 r;
    asm("xor.b64 %0, %1, %2;" : "=l"(r) : "l"(a), "l"(b));
    return r;
}
__device__ __forceinline__ u64 op_and(u64 a, u64 b) {
    u64 r;
    asm("and.b64 %0, %1, %2;" : "=l"(r) : "l"(a), "l"(b));
    return r;
}
__device__ __forceinline__ u64 op_add(u64 a, u64 b) {
    u64 r;
    asm("add.u64 %0, %1, %2;" : "=l"(r) : "l"(a), "l"(b));
    return r;
}
__device__ __forceinline__ u64 op_sub(u64 a, u64 b) {
    u64 r;
    asm("sub.u64 %0, %1, %2;" : "=l"(r) : "l"(a), "l"(b));
    return r;
}

template <class ST>
__device__ __forceinline__ u64 draw_u64(ST* st) {
    const u64 hi = (u64)curand(st);
    const u64 lo = (u64)curand(st);
    return (hi << 32) | lo;
}

// Goubin 2001 Alg. 3 arithmetic-to-Boolean conversion (63 carry rounds, U steps per loop).
template <int U, class ST>
__device__ __forceinline__ void goubin_a2b(ST* st, u64 x0, u64 x1, u64* b0, u64* b1) {
    const u64 a0 = x0, a1 = x1;
    u64 G = draw_u64(st);
    u64 T = G << 1;
    u64 X = op_xor(G, a1);
    u64 O = op_and(G, X);
    X = op_xor(T, a0);
    G = op_xor(G, X);
    G = op_and(G, a1);
    O = op_xor(O, G);
    G = op_and(T, a0);
    O = op_xor(O, G);
    static_assert(63 % U == 0, "63 rounds must be divisible by U");
#pragma unroll 1
    for (int i = 0; i < 63 / U; ++i) {
#pragma unroll
        for (int j = 0; j < U; ++j) {
            G = op_and(T, a1);
            G = op_xor(G, O);
            T = op_and(T, a0);
            G = op_xor(G, T);
            T = G << 1;
        }
    }
    *b0 = op_xor(X, T);
    *b1 = a1;
}

// Coron et al. 2015 Alg. 2-5 O(log k) Kogge-Stone arithmetic-to-Boolean conversion.
__device__ __forceinline__ u64 coron_sec_and(u64 xp, u64 yp, u64 s, u64 t, u64 u) {
    u64 z = op_xor(u, op_and(xp, yp));
    z = op_xor(z, op_and(xp, t));
    z = op_xor(z, op_and(s, yp));
    z = op_xor(z, op_and(s, t));
    return z;
}
__device__ __forceinline__ u64 coron_sec_xor(u64 xp, u64 yp, u64 u) {
    return op_xor(op_xor(xp, yp), u);
}
__device__ __forceinline__ u64 coron_sec_shift(u64 xp, u64 s, u64 t, int j) {
    return op_xor(op_xor(t, xp << j), s << j);
}

template <class ST>
__device__ __forceinline__ void coron_a2b(ST* st, u64 x0, u64 x1, u64* b0, u64* b1) {
    const u64 A = x0, r = x1;
    const u64 s = draw_u64(st);
    const u64 t = draw_u64(st);
    const u64 u = draw_u64(st);

    u64 Pp = op_xor(op_xor(A, s), r);
    u64 Gp = op_xor(s, op_and(op_xor(A, t), r));
    Gp = op_xor(Gp, op_and(t, r));

#pragma unroll
    for (int i = 1; i < 6; ++i) {
        const int sh = 1 << (i - 1);
        u64 H = coron_sec_shift(Gp, s, t, sh);
        u64 U = coron_sec_and(Pp, H, s, t, u);
        Gp = coron_sec_xor(Gp, U, u);

        H = coron_sec_shift(Pp, s, t, sh);
        Pp = coron_sec_and(Pp, H, s, t, u);
        Pp = op_xor(Pp, s);
        Pp = op_xor(Pp, u);
    }
    {
        u64 H = coron_sec_shift(Gp, s, t, 32);
        u64 U = coron_sec_and(Pp, H, s, t, u);
        Gp = coron_sec_xor(Gp, U, u);
    }
    u64 xp = op_xor(A, Gp << 1);
    xp = op_xor(xp, s << 1);
    *b0 = xp;
    *b1 = r;
}

// Goubin 2001 Boolean-to-arithmetic conversion.
__device__ __forceinline__ void goubin_b2a(u64 b0, u64 b1, u64 gam, u64* a0, u64* a1) {
    u64 t = op_xor(b0, gam);
    t = op_sub(t, gam);
    t = op_xor(t, b0);
    const u64 g = op_xor(gam, b1);
    u64 a = op_xor(b0, g);
    a = op_sub(a, g);
    a = op_xor(a, t);
    *a0 = a;
    *a1 = b1;
}

// Brosch et al. exact truncation: A2B -> arithmetic right shift -> Boolean refresh -> Goubin B2A.
template <bool CORON, int U, class ST>
__device__ __forceinline__ void exact_trunc_dev(ST* st, u64 x0, u64 x1, int k, u64* q0, u64* q1) {
    u64 b0, b1;
    if constexpr (CORON) coron_a2b(st, x0, x1, &b0, &b1);
    else goubin_a2b<U>(st, x0, x1, &b0, &b1);
    u64 s0 = (u64)((int64_t)b0 >> k);
    u64 s1 = (u64)((int64_t)b1 >> k);
    const u64 r = draw_u64(st);
    s0 = op_xor(s0, r);
    s1 = op_xor(s1, r);
    const u64 gam = draw_u64(st);
    goubin_b2a(s0, s1, gam, q0, q1);
}

// Share-local signed truncation toward zero (used for Athanasiou et al. next-token evaluation).
__device__ __forceinline__ void local_tz_pair(u64 x0, u64 x1, int k, u64* q0, u64* q1) {
    const long long s0 = static_cast<long long>(x0);
    const long long s1 = static_cast<long long>(x1);
    const u64 mask = (1ULL << k) - 1ULL;
    *q0 = static_cast<u64>((s0 + static_cast<long long>(static_cast<u64>(s0 >> 63) & mask)) >> k);
    *q1 = static_cast<u64>((s1 + static_cast<long long>(static_cast<u64>(s1 >> 63) & mask)) >> k);
}

// Masks of the accuracy runs only: splitmix64 from one 32-bit mask word, so that the kernels need no more masks.
// Not cryptographic. The timed kernels in prior_trunc.cu take every word from ChaCha20.
struct LocalWordStream {
    u64 state;
};
__device__ __forceinline__ LocalWordStream make_local_stream(u32 w, u64 salt) {
    u64 s = ((u64)w << 32) ^ (salt * 0x9e3779b97f4a7c15ULL) ^ 0xbf58476d1ce4e5b9ULL;
    return LocalWordStream{s};
}
__device__ __forceinline__ u32 curand(LocalWordStream* st) {
    u64 z = (st->state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return (u32)(z ^ (z >> 31));
}

}  // namespace prior_trunc
