// Gadgets for several values packed into one word
#pragma once

#if defined(__CUDACC__)
#define PS_FN static __device__ __forceinline__
#else
#define PS_FN static inline
#endif

namespace maskedml {
namespace pshort {
typedef unsigned int u32;
typedef unsigned long long u64;

template <class T> struct Sh { T s0, s1; };

#if defined(__CUDACC__)
PS_FN u32 op_xor(u32 a, u32 b) {
    u32 r;
    asm("xor.b32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
// x ? a : b, bit by bit
PS_FN u32 op_mux(u32 x, u32 a, u32 b) {
    u32 r;
    asm("lop3.b32 %0, %1, %2, %3, 0xCA;" : "=r"(r) : "r"(x), "r"(a), "r"(b));
    return r;
}
// a ^ (b & x)
PS_FN u32 op_axb(u32 a, u32 b, u32 x) {
    u32 r;
    asm("lop3.b32 %0, %1, %2, %3, 0x78;" : "=r"(r) : "r"(a), "r"(b), "r"(x));
    return r;
}
// a << n
PS_FN u32 op_shl(u32 a, int n) {
    u32 r;
    asm("shl.b32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(n));
    return r;
}
PS_FN u64 op_shl(u64 a, int n) {
    u64 r;
    asm("shl.b64 %0, %1, %2;" : "=l"(r) : "l"(a), "r"(n));
    return r;
}
#else
PS_FN u32 op_xor(u32 a, u32 b) { return a ^ b; }
PS_FN u32 op_mux(u32 x, u32 a, u32 b) { return (x & a) | (~x & b); }
PS_FN u32 op_axb(u32 a, u32 b, u32 x) { return a ^ (b & x); }
PS_FN u32 op_shl(u32 a, int n) { return a << n; }
PS_FN u64 op_shl(u64 a, int n) { return a << n; }
#endif
PS_FN u32 op_sel(u32 z, u32 a, u32 b) { return z ? a : b; }          // z is public
PS_FN u64 op_sel(u32 z, u64 a, u64 b) { return z ? a : b; }
PS_FN u32 hi32(u64 a) { return (u32)(a >> 32); }
PS_FN u32 lo32(u64 a) { return (u32)a; }
PS_FN u64 wide(u32 a) { return (u64)a; }
PS_FN u64 join(u32 lo, u32 hi) { return ((u64)hi << 32) | (u64)lo; }

template <class T>
PS_FN Sh<T> and_gate(const Sh<T>& x, const Sh<T>& y, const T& r) {
    const T t1 = op_xor(y.s1, r);
    const T t0 = op_xor(y.s0, r);
    return Sh<T>{op_axb(op_mux(x.s0, y.s0, r), t1, x.s0),
                 op_axb(op_mux(x.s1, y.s1, r), t0, x.s1)};
}

template <int D, u32 M, class T>
PS_FN void fold(Sh<T>& G, Sh<T>& P, const T& rg, const T& rp) {
    const Sh<T> Ph{(P.s0 >> D) & M, (P.s1 >> D) & M};
    const Sh<T> Gh{(G.s0 >> D) & M, (G.s1 >> D) & M};
    const Sh<T> q = and_gate(Ph, G, rg);
    P = and_gate(Ph, P, rp);
    G = Sh<T>{Gh.s0 ^ q.s0, Gh.s1 ^ q.s1};
}
template <int D, u32 M, class T>
PS_FN Sh<T> fold_last(const Sh<T>& G, const Sh<T>& P, const T& rg) {
    const Sh<T> Ph{(P.s0 >> D) & M, (P.s1 >> D) & M};
    const Sh<T> Gh{(G.s0 >> D) & M, (G.s1 >> D) & M};
    const Sh<T> q = and_gate(Ph, G, rg);
    return Sh<T>{Gh.s0 ^ q.s0, Gh.s1 ^ q.s1};
}

template <u32 S, class T>
PS_FN void leaf(const T& x0, const T& x1, const T& r, Sh<T>& G, Sh<T>& P) {
    const T t = op_xor(x1, r);
    G = Sh<T>{op_mux(x0, t, r) & ~S, r & ~S};
    P = Sh<T>{x0 | S, x1 & ~S};
}

template <class T> struct Signs { Sh<T> s; T rb, rrb; };

template <int N, class T>
PS_FN Signs<T> lane_signs(const T& x0, const T& x1, const T& w0, const T& w1, const T& w2) {
    static_assert(N == 32 || N == 16 || N == 8 || N == 4, "lane width");
    constexpr u32 S = N == 32 ? 0x80000000u : N == 16 ? 0x80008000u : N == 8 ? 0x80808080u : 0x88888888u;
    constexpr u32 L = S >> (N - 1);
    Sh<T> G, P;
    leaf<S>(x0, x1, w0, G, P);
    fold<1, 0x55555555u>(G, P, w1 & 0x55555555u, (w1 >> 1) & 0x55555555u);
    Sh<T> C;
    T rb, rrb;
    if constexpr (N == 4) {
        C = fold_last<2, 0x11111111u>(G, P, w2 & 0x11111111u);
        rb = (w2 >> 1) & L;
        rrb = (w2 >> 2) & L;
    } else {
        fold<2, 0x11111111u>(G, P, w2 & 0x11111111u, (w2 >> 1) & 0x11111111u);
        if constexpr (N == 8) {
            C = fold_last<4, 0x01010101u>(G, P, (w2 >> 2) & 0x01010101u);
            rb = (w2 >> 3) & L;
            rrb = (w2 >> 6) & L;
        } else {
            fold<4, 0x01010101u>(G, P, (w2 >> 2) & 0x01010101u, (w2 >> 3) & 0x01010101u);
            if constexpr (N == 16) {
                C = fold_last<8, 0x00010001u>(G, P, (w2 >> 6) & 0x00010001u);
                rb = (w2 >> 7) & L;
                rrb = (w2 >> 14) & L;
            } else {
                fold<8, 0x00010001u>(G, P, (w2 >> 6) & 0x00010001u, (w2 >> 7) & 0x00010001u);
                C = fold_last<16, 1u>(G, P, (w2 >> 14) & 1u);
                rb = (w2 >> 15) & L;
                rrb = (w2 >> 30) & L;
            }
        }
    }
    return Signs<T>{Sh<T>{C.s0 ^ ((x0 >> (N - 1)) & L), C.s1 ^ ((x1 >> (N - 1)) & L)}, rb, rrb};
}

template <class T>
PS_FN Signs<T> sign16(const T& x0, const T& x1, const T& w0, const T& w1) {
    Sh<T> G, P;
    leaf<0x8000u>(x0, x1, w0 & 0xFFFFu, G, P);
    fold<1, 0x5555u>(G, P, (w0 >> 16) & 0x5555u, (w0 >> 17) & 0x5555u);
    fold<2, 0x1111u>(G, P, w1 & 0x1111u, (w1 >> 1) & 0x1111u);
    fold<4, 0x0101u>(G, P, (w1 >> 2) & 0x0101u, (w1 >> 3) & 0x0101u);
    const Sh<T> C = fold_last<8, 1u>(G, P, (w1 >> 6) & 1u);
    return Signs<T>{Sh<T>{C.s0 ^ (x0 >> 15), C.s1 ^ (x1 >> 15)}, (w1 >> 7) & 1u, (w1 >> 14) & 1u};
}

template <class T>
PS_FN Signs<T> sign8(const T& x0, const T& x1, const T& w0) {
    Sh<T> G, P;
    leaf<0x80u>(x0, x1, w0 & 0xFFu, G, P);
    fold<1, 0x55u>(G, P, (w0 >> 8) & 0x55u, (w0 >> 9) & 0x55u);
    fold<2, 0x11u>(G, P, (w0 >> 16) & 0x11u, (w0 >> 17) & 0x11u);
    const Sh<T> C = fold_last<4, 1u>(G, P, (w0 >> 18) & 1u);
    return Signs<T>{Sh<T>{C.s0 ^ (x0 >> 7), C.s1 ^ (x1 >> 7)}, (w0 >> 19) & 1u, (w0 >> 22) & 1u};
}

template <class T>
PS_FN Signs<T> sign64(const T& x0l, const T& x0h, const T& x1l, const T& x1h,
                      const T& w0, const T& w1, const T& w2, const T& w3, const T& w4, const T& w5) {
    Sh<T> Gl, Pl, Gh, Ph;
    leaf<0u>(x0l, x1l, w0, Gl, Pl);
    leaf<0x80000000u>(x0h, x1h, w1, Gh, Ph);
    fold<1, 0x55555555u>(Gl, Pl, w2 & 0x55555555u, (w2 >> 1) & 0x55555555u);
    fold<1, 0x55555555u>(Gh, Ph, w3 & 0x55555555u, (w3 >> 1) & 0x55555555u);
    Sh<T> G{Gl.s0 | (Gh.s0 << 1), Gl.s1 | (Gh.s1 << 1)};
    Sh<T> P{Pl.s0 | (Ph.s0 << 1), Pl.s1 | (Ph.s1 << 1)};
    fold<2, 0x33333333u>(G, P, w4 & 0x33333333u, (w4 >> 2) & 0x33333333u);
    fold<4, 0x03030303u>(G, P, w5 & 0x03030303u, (w5 >> 2) & 0x03030303u);
    fold<8, 0x00030003u>(G, P, (w5 >> 4) & 0x00030003u, (w5 >> 6) & 0x00030003u);
    fold<16, 3u>(G, P, (w5 >> 12) & 3u, (w5 >> 14) & 3u);
    const Sh<T> C = fold_last<1, 1u>(G, P, (w5 >> 28) & 1u);
    return Signs<T>{Sh<T>{C.s0 ^ (x0h >> 31), C.s1 ^ (x1h >> 31)}, (w5 >> 29) & 1u, (w5 >> 30) & 1u};
}

// The opened bits of the conversion: s0 ^ s1 ^ rb, at bit 0 of every lane.
template <class T>
PS_FN T open_bits(const Sh<T>& s, const T& rb, const T& rrb) {
    return op_xor(op_xor(s.s0, op_xor(rb, rrb)), op_xor(s.s1, rrb));
}

template <class T, class D>
PS_FN Sh<D> bit_to_arith(const T& z, const T& rbit, const D& rr) {
    const D a0 = wide(rbit) - rr;
    return Sh<D>{op_sel(z, 1ull - a0, a0), op_sel(z, 0ull - rr, rr)};
}

template <class T, class D>
PS_FN Sh<D> signs_to_arith1(const Signs<T>& g, const D& rr) {
    return bit_to_arith(open_bits(g.s, g.rb, g.rrb), g.rb, rr);
}

template <class T, class D>
PS_FN D add_hi(const D& a, const T& h) { return join(lo32(a), hi32(a) + h); }

// Truncation, 1 <= k <= 29, one word. c is share 0 (with its bias), r is minus share 1.
template <class T, class D>
PS_FN void ts1_core(const D& c, const D& r, int k, const T& w, D* q0, D* q1) {
    const D cp = (c & 0x7FFFFFFFFFFFFFFFull) >> k;
    const D rp = (r & 0x7FFFFFFFFFFFFFFFull) >> k;
    const T u = hi32(c) >> 31;
    const T v = hi32(r) >> 31;
    const T rb = w & 1u;
    const T rrb = (w >> 1) & 1u;
    const T R = op_shl(w >> 2, 31 - k);                     // k+1 random bits, in place before any subtraction
    const T z = op_xor(op_xor(u, op_xor(rb, rrb)), op_xor(v, rrb));
    const T a0 = op_shl(rb, 31 - k) - R;
    const T h0 = op_sel(z, (1u << (31 - k)) - a0, a0);
    const T h1 = op_sel(z, 0u - R, R);
    *q0 = add_hi(cp, h0);
    *q1 = add_hi(0ull - rp, h1);
}

// Truncation, 1 <= k <= 61, two words.
template <class T, class D>
PS_FN void ts2_core(const D& c, const D& r, int k, const T& w0, const T& w1, D* q0, D* q1) {
    const D cp = (c & 0x7FFFFFFFFFFFFFFFull) >> k;
    const D rp = (r & 0x7FFFFFFFFFFFFFFFull) >> k;
    const T u = hi32(c) >> 31;
    const T v = hi32(r) >> 31;
    const T rb = w0 & 1u;
    const T rrb = (w0 >> 1) & 1u;
    const D R = op_shl((wide(w1) << 30) | wide(w0 >> 2), 63 - k);
    const T z = op_xor(op_xor(u, op_xor(rb, rrb)), op_xor(v, rrb));
    const D a0 = op_shl(wide(rb), 63 - k) - R;
    *q0 = cp + op_sel(z, (1ull << (63 - k)) - a0, a0);
    *q1 = (0ull - rp) + op_sel(z, 0ull - R, R);
}

typedef Sh<u64> Share64;

template <int AT, class WS> PS_FN u64 word64(const WS& ws) { return ((u64)ws.w[AT] << 32) | (u64)ws.w[AT + 1]; }

template <class WS> PS_FN Share64 ltz32(const WS& ws, u64 v0, u64 v1) {
    constexpr int AT = 0;
    return signs_to_arith1(lane_signs<32>((u32)v0, (u32)v1, ws.w[AT], ws.w[AT + 1], ws.w[AT + 2]), word64<AT + 3>(ws));
}
template <class WS> PS_FN Share64 ltz16(const WS& ws, u64 v0, u64 v1) {
    constexpr int AT = 0;
    return signs_to_arith1(sign16((u32)v0 & 0xFFFFu, (u32)v1 & 0xFFFFu, ws.w[AT], ws.w[AT + 1]), word64<AT + 2>(ws));
}
template <class WS> PS_FN Share64 ltz8(const WS& ws, u64 v0, u64 v1) {
    constexpr int AT = 0;
    return signs_to_arith1(sign8((u32)v0 & 0xFFu, (u32)v1 & 0xFFu, ws.w[AT]), word64<AT + 1>(ws));
}
template <class WS> PS_FN Share64 ltz64(const WS& ws, u64 v0, u64 v1) {
    constexpr int AT = 0;
    return signs_to_arith1(sign64((u32)v0, (u32)(v0 >> 32), (u32)v1, (u32)(v1 >> 32), ws.w[AT], ws.w[AT + 1], ws.w[AT + 2],
                                  ws.w[AT + 3], ws.w[AT + 4], ws.w[AT + 5]), word64<AT + 6>(ws));
}

}  // namespace pshort
}  // namespace maskedml
