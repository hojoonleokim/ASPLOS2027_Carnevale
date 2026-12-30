// GELU
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdint>

#include "trunc_ts.cuh"
#include "pini_ltz.cuh"
#include "aes_root.cuh"
#include "mask_stream.cuh"

using namespace maskedml::pini;

template <class RNG> struct gelu_stream {
    RNG st;
    __device__ __forceinline__ gelu_stream(const MaskBlock<RNG>& mblk, u64 seed, u64 index) { mask_init(&st, mblk, seed, index, 0); }
};
template <int G, bool R> struct gelu_stream<maskedml_philox::PhiloxStreamG<G, R>> {
    maskedml_philox::PhiloxContStream<false> st;
    __device__ __forceinline__ gelu_stream(const MaskBlock<maskedml_philox::PhiloxStreamG<G, R>>&, u64 seed, u64 index) { st.init(seed, index); }
};

struct GeluCoef { u64 c0S, c1, c2, c4, c6, cscale; int Sk; };

template <class ST>
static __device__ __forceinline__ void gelu_body_st(ST* st, u64 x0, u64 x1, const Share& cond2, const Share& cond1,
                                                    const GeluCoef& c, u64* r0, u64* r1) {
    ts::u64 sx0, sx1, sx2_0, sx2_1, sx4_0, sx4_1, sx6_0, sx6_1, p0, p1;
    u64 o0, o1;
    unsigned int w5 = 0;                          // the mask bits of the fifth truncation
    if constexpr (mask_hw_lowered<ST>::value) {
        ts::ts_biased(st, x0 * c.cscale, x1 * c.cscale, c.Sk, &sx0, &sx1);
    } else {
        const unsigned int wa = curand(st);
        w5 = wa >> 19;
        ts::ts1_biased(wa, x0 * c.cscale, x1 * c.cscale, c.Sk, &sx0, &sx1);
    }
    u64 q0 = c.c0S + c.c1 * sx0;
    u64 q1 = c.c1 * sx1;
    pini_mul1(st, sx0, sx1, sx0, sx1, &o0, &o1);
    if constexpr (mask_hw_lowered<ST>::value) {
        ts::ts_biased(st, o0, o1, c.Sk, &sx2_0, &sx2_1);
    } else {
        const unsigned int wb = curand(st);
        w5 |= (wb >> 19) << 13;
        ts::ts1_biased(wb, o0, o1, c.Sk, &sx2_0, &sx2_1);
    }
    q0 += c.c2 * sx2_0;
    q1 += c.c2 * sx2_1;
    pini_mul1(st, sx2_0, sx2_1, sx2_0, sx2_1, &o0, &o1);
    ts::ts1_biased_st(st, o0, o1, c.Sk, &sx4_0, &sx4_1);
    q0 += c.c4 * sx4_0;
    q1 += c.c4 * sx4_1;
    pini_mul1(st, sx4_0, sx4_1, sx2_0, sx2_1, &o0, &o1);
    ts::ts1_biased_st(st, o0, o1, c.Sk, &sx6_0, &sx6_1);
    q0 += c.c6 * sx6_0;
    q1 += c.c6 * sx6_1;
    if constexpr (mask_hw_lowered<ST>::value) ts::ts_biased(st, q0, q1, c.Sk, &p0, &p1);
    else ts::ts1_biased(w5, q0, q1, c.Sk, &p0, &p1);
    pini_mul1(st, p0, p1, cond2.s0, cond2.s1, &o0, &o1);
    const u64 y0 = x0 + o0, y1 = x1 + o1;
    pini_mul1(st, y0, y1, cond1.s0, cond1.s1, r0, r1);
}

// The comparisons for all values of a thread
template <int LANES, int NBITS, class ST>
static __device__ __forceinline__ void gelu_ltz_word(ST* st, const u64* a0, const u64* a1, u64* m0, u64* m1) {
    if constexpr (LANES == 1) {
        const Share o = ltz_st<NBITS>(st, a0[0], a1[0]);
        m0[0] = o.s0;
        m1[0] = o.s1;
    } else {
        ltz_lanes_st<LANES, NBITS>(st, a0, a1, m0, m1);
    }
}

template <int LANES, bool TREE, class RNG>
__global__ void gelu_ltz_kernel(const int64_t* __restrict__ x,
                                int64_t* __restrict__ out,
                                const int64_t* __restrict__ rmask,
                                int8_t* __restrict__ limbs,
                                int emit_mode,
                                long long N, long long F, long long S,
                                long long c0_, long long c1_, long long c2_,
                                long long c4_, long long c6_, long long cscale_,
                                int nbits, int rounds, int preshift,
                                unsigned long long seed_cond2,
                                unsigned long long seed_cond1,
                                unsigned long long seed_gelu,
                                const int64_t* __restrict__ device_seeds,
                                long long seed_offset) {
    static_assert(TREE, "TREE must be true");
    constexpr int NBITS = 64 / LANES;
    (void)nbits; (void)rounds; (void)seed_cond2; (void)seed_cond1;
    MaskBlock<RNG> mblk;
    if (device_seeds != nullptr) seed_gelu = (u64)device_seeds[seed_offset + 2];
    const long long w = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const long long words_per_row = (F + LANES - 1) / LANES;
    if (w >= N * words_per_row) return;
    long long e0 = w * LANES;
    int n = LANES;
    if (words_per_row * LANES != F) {
        const long long i = w / words_per_row;
        const long long left = F - (w - i * words_per_row) * LANES;
        e0 -= i * (words_per_row * LANES - F);
        if (left < LANES) n = (int)left;
    }
    const long long flat = N * F;
    const u64 c3 = (u64)(3 * S);
    const GeluCoef c{(u64)(c0_ * S), (u64)c1_, (u64)c2_, (u64)c4_, (u64)c6_, (u64)cscale_, 63 - (int)__clzll((u64)S)};

    u64 X0[LANES], X1[LANES], R0[LANES], R1[LANES];
    #pragma unroll
    for (int L = 0; L < LANES; ++L) {
        X0[L] = X1[L] = 0;
        if (L < n) {
            X0[L] = (u64)x[e0 + L];
            X1[L] = (u64)x[e0 + L + flat];
        }
    }
    gelu_stream<RNG> gs(mblk, seed_gelu, (u64)w);
    auto* st = &gs.st;
    if constexpr (!mask_hw_lowered<RNG>::value && NBITS >= 32) {
        #pragma unroll
        for (int L = 0; L < LANES; ++L) {
            const Share k2 = ltz_st<NBITS>(st, (u64)((long long)(X0[L] - c3) >> preshift), (u64)((long long)X1[L] >> preshift));
            const Share k1 = ltz_st<NBITS>(st, (u64)((long long)((u64)0 - X0[L] - c3) >> preshift), (u64)((long long)((u64)0 - X1[L]) >> preshift));
            gelu_body_st(st, X0[L], X1[L], k2, k1, c, &R0[L], &R1[L]);
        }
    } else {
        u64 a0[LANES], a1[LANES], C2_0[LANES], C2_1[LANES], C1_0[LANES], C1_1[LANES];
        #pragma unroll
        for (int L = 0; L < LANES; ++L) {
            a0[L] = (u64)((long long)(X0[L] - c3) >> preshift);
            a1[L] = (u64)((long long)X1[L] >> preshift);
        }
        gelu_ltz_word<LANES, NBITS>(st, a0, a1, C2_0, C2_1);
        #pragma unroll
        for (int L = 0; L < LANES; ++L) {
            a0[L] = (u64)((long long)((u64)0 - X0[L] - c3) >> preshift);
            a1[L] = (u64)((long long)((u64)0 - X1[L]) >> preshift);
        }
        gelu_ltz_word<LANES, NBITS>(st, a0, a1, C1_0, C1_1);
        #pragma unroll
        for (int L = 0; L < LANES; ++L)
            gelu_body_st(st, X0[L], X1[L], Share{C2_0[L], C2_1[L]}, Share{C1_0[L], C1_1[L]}, c, &R0[L], &R1[L]);
    }
    if (emit_mode != 2) {
        #pragma unroll
        for (int L = 0; L < LANES; ++L)
            if (L < n) out[e0 + L] = (int64_t)R0[L];
        #pragma unroll
        for (int L = 0; L < LANES; ++L)
            if (L < n) out[e0 + L + flat] = (int64_t)R1[L];
    }
    #pragma unroll
    for (int L = 0; L < LANES; ++L) {
        if (L >= n) continue;
        const long long e = e0 + L;
        if (emit_mode != 0) {
            unsigned long long v = maskedml::pini::pini_add_pin(
                maskedml::pini::pini_pin_bar_u64(
                    maskedml::pini::pini_sub_pin(R0[L], (u64)rmask[e])),
                R1[L]);
            int8_t* dst = limbs + e;
            #pragma unroll 1
            for (int l = 0; l < 8; ++l) {
                *dst = (int8_t)((int)(v & 0xFFu) - 128);
                v >>= 8;
                dst += flat;
            }
        }
    }
}

void gelu_ltz_cuda_launch(const int64_t* x, int64_t* out,
                          long long N, long long F, long long S,
                          long long c0, long long c1, long long c2,
                          long long c4, long long c6, long long cscale,
                          int preshift,
                          unsigned long long seed_cond2,
                          unsigned long long seed_cond1,
                          unsigned long long seed_gelu, const int64_t* device_seeds,
                          long long seed_offset, cudaStream_t stream) {
    // two 32-bit lanes per word; all masks come from seed_gelu
    long long words_per_row = (F + 1) / 2;
    long long total = N * words_per_row;
    const int threads = 384;
    long long blocks = (total + threads - 1) / threads;
    MASKEDML_MASK_DISPATCH((
        gelu_ltz_kernel<2, true, RNGSEL><<<(unsigned int)blocks, threads,
                                    mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
            x, out, nullptr, nullptr, 0, N, F, S, c0, c1, c2, c4, c6,
            cscale, 32, 5, preshift, seed_cond2, seed_cond1,
            seed_gelu, device_seeds, seed_offset)));
}

MASKEDML_AES_ROOT_DEFINE
