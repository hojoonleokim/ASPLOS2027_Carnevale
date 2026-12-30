// Softmax: exponential function, sum of a row, and normalization
#pragma once
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdint>
#include <cstdlib>
#include <c10/util/Exception.h>
#include "trunc_ts.cuh"
#include "pini_ltz.cuh"
#include "maskedml_knobs.h"
#include "aes_root.cuh"
#include "mask_stream.cuh"

using namespace maskedml::pini;

#ifdef MASKEDML_ENABLE_HWFIFO
template <int LANES, bool TREE, bool AMASK>
struct HwFifoSmMinBlocks { static constexpr int value = 1; };
#endif

namespace sm_short {
struct Blk16 { unsigned int w[16]; };
__device__ __forceinline__ Blk16 gen_block_inline(u64 nonce, u64 block, unsigned int ord) {
    const unsigned int keep = (nonce & MML_MASK_ZERO_BIT) ? 0u : 0xffffffffu;
    unsigned int in[16];
    maskedml_chacha::chacha_state(maskedml_aes::AES_ROOT_RK, nonce & ~MML_MASK_ZERO_BIT, block, ord, in);
    Blk16 out;
    maskedml_chacha::chacha_block(in, out.w);
    #pragma unroll
    for (int k = 0; k < 16; ++k) out.w[k] &= keep;
    return out;
}
static __device__ __noinline__ Blk16 gen_block(u64 nonce, u64 block, unsigned int ord) { return gen_block_inline(nonce, block, ord); }
template <bool CALL> struct CcStream { u64 nonce, block; unsigned int ord; int have; unsigned int w[16]; };
template <bool CALL>
__device__ __forceinline__ unsigned int curand(CcStream<CALL>* s) {
    if (s->have == 0) {
        Blk16 b;
        if constexpr (CALL) b = gen_block(s->nonce, s->block, s->ord);
        else b = gen_block_inline(s->nonce, s->block, s->ord);
        ++s->ord;
        #pragma unroll
        for (int k = 0; k < 16; ++k) s->w[k] = b.w[k];
        s->have = 16;
    }
    const int i = 16 - s->have;
    --s->have;
    return maskedml_chacha::chacha_select(s->w, i);
}
template <bool CALL>
__device__ __forceinline__ u64 random_u64(CcStream<CALL>* s) {
    const unsigned int hi = curand(s);
    const unsigned int lo = curand(s);
    return ((u64)hi << 32) | (u64)lo;
}

template <class RNG, bool CALL = true>
using stream_t = typename std::conditional<mask_group_gain<RNG, 8>::value, CcStream<CALL>,
                 typename std::conditional<mask_philox_stream<RNG>::value, maskedml_philox::PhiloxContStream<false>, RNG>::type>::type;
template <class RNG, class ST>
__device__ __forceinline__ void open(ST* st, const MaskBlock<RNG>& mblk, u64 nonce, u64 index) {
    if constexpr (mask_group_gain<RNG, 8>::value) { st->nonce = nonce; st->block = index; st->ord = 0u; st->have = 0; }
    else if constexpr (mask_philox_stream<RNG>::value) st->init(nonce, index);
    else mask_init(st, mblk, nonce, index, 0);
}
// Tells the compiler that a new block of the generator begins
template <class ST> __device__ __forceinline__ void at_block_edge(ST*) {}
template <bool CALL> __device__ __forceinline__ void at_block_edge(CcStream<CALL>* s) { s->have = 0; }
template <bool N> __device__ __forceinline__ void at_block_edge(maskedml_philox::PhiloxContStream<N>* s) { s->have = 0; }
template <> __device__ __forceinline__ void at_block_edge(maskedml_aes::AesStream* s) { s->have = 0; }

template <class ST>
__device__ __forceinline__ void square(ST* st, u64& y0, u64& y1, int lgS) {
    u64 o0, o1;
    pini_mul1(st, y0, y1, y0, y1, &o0, &o1);
    ts::ts1_nonneg_st(st, o0, o1, lgS, &y0, &y1);          // y*y >= 0
}

template <class RNG, int EXPT, class ST>
__device__ __forceinline__ void exp32(ST* st, u64 a0, u64 a1, u64 sub0, u64 sub1, long long S, int lgS, u64* r0, u64* r1) {
    const Share m = ltz_st<32>(st, a0, a1);
    u64 y0, y1, o0, o1;
    ts::ts1_biased_st(st, sub0, sub1, EXPT, &y0, &y1);
    y0 += (u64)S;
    pini_mul1(st, y0, y1, m.s0, m.s1, &o0, &o1);
    y0 = o0; y1 = o1;
    if constexpr (mask_is_hwfifo<RNG>::value) {
        #pragma unroll 1
        for (int t = 0; t < EXPT; ++t) square(st, y0, y1, lgS);
    } else if constexpr (mask_block_words<RNG>::value == 16) {
        #pragma unroll
        for (int t = 0; t < EXPT; ++t) square(st, y0, y1, lgS);
    } else {
        static_assert(EXPT % 4 == 0, "four squarings take three 4-word blocks");
        at_block_edge(st);
        #pragma unroll 1
        for (int t = 0; t < EXPT; t += 4) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) square(st, y0, y1, lgS);
            at_block_edge(st);                              // 12 words a turn
        }
    }
    *r0 = y0; *r1 = y1;
}

template <class RNG, int EXPT, class ST>
__device__ __forceinline__ void exp8_tail(ST* st, unsigned int w, const Share& m, u64 sub0, u64 sub1, long long S, int lgS, u64* r0, u64* r1) {
    u64 y0, y1, o0, o1;
    if constexpr (mask_is_hwfifo<RNG>::value) ts::ts1_biased_st(st, sub0, sub1, EXPT, &y0, &y1);
    else ts::ts1_biased(w, sub0, sub1, EXPT, &y0, &y1);
    y0 += (u64)S;
    pini_mul1(st, y0, y1, m.s0, m.s1, &o0, &o1);
    y0 = o0; y1 = o1;
    #pragma unroll
    for (int t = 0; t < EXPT; ++t) square(st, y0, y1, lgS);
    *r0 = y0; *r1 = y1;
}

}  // namespace sm_short

struct Bert128SoftmaxSeeds {
    unsigned long long s[30];
};

__device__ __forceinline__ unsigned long long b128_seed_at(
        int idx, const Bert128SoftmaxSeeds& hs,
        const int64_t* __restrict__ dseeds, long long soff) {
    return dseeds ? (unsigned long long)dseeds[soff + idx] : hs.s[idx];
}

template <class RNG> struct sm_norm_group { static const int value = mask_block_words<RNG>::value == 16 ? 5 : 4; };
template <class RNG, int G>
__global__ void softmax_normalize_kernel(const int64_t* __restrict__ exp_vals,
                                         const int64_t* __restrict__ rec,
                                         int64_t* __restrict__ out,
                                         long long P, long long Sk, long long S,
                                         unsigned long long seed,
                                         const int64_t* __restrict__ device_seeds,
                                         long long seed_offset) {
    MaskBlock<RNG> mblk;
    if (device_seeds != nullptr)
        seed = (u64)device_seeds[seed_offset];
    const int W = (int)blockDim.x;
    const unsigned int R = (unsigned int)((Sk + G * W - 1) / (G * W));
    const unsigned int c = blockIdx.x * blockDim.y + threadIdx.y;
    const long long row = c / R;
    const long long f0 = (long long)(c % R) * (G * W) + threadIdx.x;
    if (row >= P || f0 >= Sk) return;
    const u64 rs0 = (u64)rec[row], rs1 = (u64)rec[row + P];
    const int k = __ffsll((unsigned long long)S) - 1;
    const int64_t* const e0 = exp_vals + row * Sk;
    const int64_t* const e1 = e0 + P * Sk;
    int64_t* const q0 = out + row * Sk;
    int64_t* const q1 = q0 + P * Sk;
    sm_short::stream_t<RNG, false> st;
    sm_short::open<RNG>(&st, mblk, seed, (u64)c * (u64)W + (u64)threadIdx.x);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    u64 x0[G], x1[G], z0[G], z1[G];
    const auto load = [&](const int64_t* e, u64* x) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const long long f = f0 + (long long)g * W;
            x[g] = f < Sk ? (u64)e[f] : 0ULL;
        }
    };
    const auto store = [&](int64_t* q, const u64* z) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const long long f = f0 + (long long)g * W;
            if (f < Sk) q[f] = (int64_t)z[g];
        }
    };
    load(e0, x0);
    load(e1, x1);
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        u64 o0, o1;
        pini_mul1(&st, x0[g], x1[g], rs0, rs1, &o0, &o1);
        ts::ts1_nonneg_st(&st, o0, o1, k, &z0[g], &z1[g]);
    }
    store(q0, z0);
    store(q1, z1);
#else
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const long long f = f0 + (long long)g * W;
        if (f >= Sk) break;
        u64 o0, o1, z0, z1;
        pini_mul1(&st, (u64)e0[f], (u64)e1[f], rs0, rs1, &o0, &o1);
        ts::ts1_nonneg_st(&st, o0, o1, k, &z0, &z1);
        q0[f] = (int64_t)z0;
        q1[f] = (int64_t)z1;
    }
#endif
}

template <int LANES, bool TREE, bool AMASK, int AMFREE, class RNG, int EXPT = 0>
__device__ __forceinline__ void softmax_exp_sum_masked_body(
                                              const MaskBlock<RNG>& mblk,
                                              const int64_t* __restrict__ x,
                                              const int64_t* __restrict__ mx,
                                              const int64_t* __restrict__ am,
                                              int64_t* __restrict__ exp_vals,
                                              int64_t* __restrict__ sum,
                                              long long P, long long Sk, int T,
                                              long long S, long long cthr,
                                              int nbits, int rounds, int preshift,
                                              int tpr, long long hS, long long Bm,
                                              long long mq, long long past_q,
                                              unsigned long long seed_ltz,
                                              unsigned long long seed_exp,
                                              bool causal,
                                              const int64_t* __restrict__
                                                  starts,
                                              const int64_t* __restrict__
                                                  device_seeds,
                                              long long seed_offset,
                                              long long row_lo, long long row_hi) {
    if (device_seeds != nullptr) {
        seed_ltz = (u64)device_seeds[seed_offset];
        seed_exp = (u64)device_seeds[seed_offset + 1];
    }
    const int tpr_sh = __ffs(tpr) - 1;
    const int r = threadIdx.x >> tpr_sh;
    const int tir = threadIdx.x & (tpr - 1);
    long long i = row_lo + blockIdx.x * (long long)(blockDim.x >> tpr_sh) + r;
    const bool live = i < row_hi;
    __shared__ u64 ws0[8];
    __shared__ u64 ws1[8];

    long long words_per_row = (Sk + LANES - 1) / LANES;
    long long amr0 = 0, amr1 = 0;
    if (live && AMASK) {
        long long amrow = (i / hS) * mq + (i % mq);
        amr0 = amrow * Sk; amr1 = (amrow + Bm * mq) * Sk;
    }
    long long sk_eff = Sk;
    if (causal && (AMASK || AMFREE != 0) && mq > 1 && live)
        sk_eff = (past_q >= 0 ? past_q : (Sk - mq)) + (i % mq) + 1;
    long long lo_i = 0;
    if (causal && (AMASK || AMFREE != 0) && mq > 1 && live &&
        starts != nullptr) {
        lo_i = starts[i / hS];
        const long long eye = sk_eff - 1;
        if (lo_i > eye) lo_i = eye;
        if (lo_i < 0) lo_i = 0;
    }
    u64 mx0 = 0, mx1 = 0;
    if (live) {
        mx0 = (u64)mx[i]; mx1 = (u64)mx[i + P];
    }
    const long long w_lo = lo_i / LANES;
    const long long words_eff = (sk_eff + LANES - 1) / LANES;
    const int lgS = __ffsll((unsigned long long)S) - 1;
    u64 p0 = 0, p1 = 0;
    for (long long wcol = w_lo + tir; live && wcol < words_eff; wcol += tpr) {
        long long base = wcol * LANES;
        if constexpr (LANES == 1) {
            const long long f = base;
            if (f >= sk_eff || f < lo_i) continue;
            const long long idx0 = i * Sk + f, idx1 = (i + P) * Sk + f;
            u64 xv0 = (u64)x[idx0], xv1 = (u64)x[idx1];
            if constexpr (AMASK) {
                xv0 += (u64)am[amr0 + f];
                xv1 += (u64)am[amr1 + f];
            }
            const u64 sub0 = pini_sub_pin(xv0, mx0);
            const u64 sub1 = pini_sub_pin(xv1, mx1);
            const u64 a0 = (u64)((long long)((u64)0 - sub0 - (u64)cthr) >> preshift);
            const u64 a1 = (u64)((long long)((u64)0 - sub1) >> preshift);
            sm_short::stream_t<RNG> st;
            sm_short::open<RNG>(&st, mblk, seed_exp, (u64)idx0);
            u64 y0, y1;
            sm_short::exp32<RNG, EXPT>(&st, a0, a1, sub0, sub1, S, lgS, &y0, &y1);
            exp_vals[idx0] = (int64_t)y0;
            exp_vals[idx1] = (int64_t)y1;
            p0 += y0;
            p1 += y1;
            continue;
        }
        if constexpr (LANES == 8) {
            static_assert(EXPT == 3, "four fields of 6 bits in the truncation word, 56 words per half");
            sm_short::stream_t<RNG> st;
            sm_short::open<RNG>(&st, mblk, seed_exp, (u64)(i * words_per_row + wcol));
            const auto prep = [&](long long f, u64& s0, u64& s1, u64& a0, u64& a1) {
                s0 = s1 = a0 = a1 = 0;
                if (f >= sk_eff || f < lo_i) return;
                u64 xv0 = (u64)x[i * Sk + f], xv1 = (u64)x[(i + P) * Sk + f];
                if constexpr (AMASK) {
                    xv0 += (u64)am[amr0 + f];
                    xv1 += (u64)am[amr1 + f];
                }
                s0 = pini_sub_pin(xv0, mx0);
                s1 = pini_sub_pin(xv1, mx1);
                a0 = (u64)((long long)((u64)0 - s0 - (u64)cthr) >> preshift);
                a1 = (u64)((long long)((u64)0 - s1) >> preshift);
            };
            const auto emit = [&](long long f, u64 y0, u64 y1) {
                exp_vals[i * Sk + f] = (int64_t)y0;
                exp_vals[(i + P) * Sk + f] = (int64_t)y1;
                p0 += y0;
                p1 += y1;
            };
            if constexpr (mask_is_hwfifo<RNG>::value) {
                u64 Y0[8], Y1[8], A0[8], A1[8], M0[8], M1[8];
                #pragma unroll
                for (int L = 0; L < 8; ++L) prep(base + L, Y0[L], Y1[L], A0[L], A1[L]);
                ltz_lanes_st<8, 8>(&st, A0, A1, M0, M1);
                #pragma unroll
                for (int L = 0; L < 8; ++L) {
                    if (base + L >= sk_eff || base + L < lo_i) continue;
                    u64 y0, y1;
                    sm_short::exp8_tail<RNG, EXPT>(&st, 0u, Share{M0[L], M1[L]}, Y0[L], Y1[L], S, lgS, &y0, &y1);
                    emit(base + L, y0, y1);
                }
            } else {
                const auto half = [&](long long b4) {
                    u64 Y0[4], Y1[4];
                    unsigned int q0 = 0, q1 = 0;
                    #pragma unroll
                    for (int L = 0; L < 4; ++L) {
                        u64 a0, a1;
                        prep(b4 + L, Y0[L], Y1[L], a0, a1);
                        q0 |= ((unsigned int)a0 & 0xFFu) << (8 * L);
                        q1 |= ((unsigned int)a1 & 0xFFu) << (8 * L);
                    }
                    const unsigned int w0 = curand(&st), w1 = curand(&st), w2 = curand(&st);
                    const maskedml::pshort::Signs<unsigned int> g = maskedml::pshort::lane_signs<8>(q0, q1, w0, w1, w2);
                    const unsigned int z = maskedml::pshort::open_bits(g.s, g.rb, g.rrb);
                    const unsigned int wt = curand(&st);
                    #pragma unroll
                    for (int L = 0; L < 4; ++L) {
                        const u64 rr = random_u64(&st);
                        const maskedml::pshort::Share64 m =
                            maskedml::pshort::bit_to_arith((z >> (8 * L)) & 1u, (g.rb >> (8 * L)) & 1u, rr);
                        u64 y0, y1;
                        sm_short::exp8_tail<RNG, EXPT>(&st, wt >> (6 * L), Share{m.s0, m.s1}, Y0[L], Y1[L], S, lgS, &y0, &y1);
                        if (b4 + L < sk_eff && b4 + L >= lo_i) emit(b4 + L, y0, y1);
                    }
                };
                if constexpr (mask_block_words<RNG>::value == 16) {
                    half(base);
                    half(base + 4);
                } else {
                    #pragma unroll 1
                    for (int h = 0; h < 8; h += 4) {
                        half(base + h);
                        sm_short::at_block_edge(&st);
                    }
                }
            }
            continue;
        }
    }
    if (causal && sk_eff < Sk) {
        for (long long f = sk_eff + tir; live && f < Sk; f += tpr) {
            exp_vals[i * Sk + f] = 0;
            exp_vals[(i + P) * Sk + f] = 0;
        }
    }
    if (causal && lo_i > 0) {
        for (long long f = tir; live && f < lo_i; f += tpr) {
            exp_vals[i * Sk + f] = 0;
            exp_vals[(i + P) * Sk + f] = 0;
        }
    }
    if (tpr <= 32) {
        for (int off = tpr >> 1; off > 0; off >>= 1) {
            p0 += __shfl_xor_sync(0xffffffffu, p0, off);
            p1 += __shfl_xor_sync(0xffffffffu, p1, off);
        }
        if (live && tir == 0) {
            sum[i] = (int64_t)p0;
            sum[i + P] = (int64_t)p1;
        }
    } else {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            p0 += __shfl_xor_sync(0xffffffffu, p0, off);
            p1 += __shfl_xor_sync(0xffffffffu, p1, off);
        }
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        if (lane == 0) { ws0[warp] = p0; ws1[warp] = p1; }
        __syncthreads();
        const int wpr = tpr >> 5;
        if (tir < 32) {
            const int wbase = r * wpr;
            p0 = (lane < wpr) ? ws0[wbase + lane] : 0ULL;
            p1 = (lane < wpr) ? ws1[wbase + lane] : 0ULL;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                p0 += __shfl_xor_sync(0xffffffffu, p0, off);
                p1 += __shfl_xor_sync(0xffffffffu, p1, off);
            }
            if (live && lane == 0) {
                sum[i] = (int64_t)p0;
                sum[i + P] = (int64_t)p1;
            }
        }
    }
}

template <int LANES, bool TREE, bool AMASK, int AMFREE, class RNG, int EXPT = 0>
__global__ void softmax_exp_sum_masked_kernel(const int64_t* __restrict__ x,
                                              const int64_t* __restrict__ mx,
                                              const int64_t* __restrict__ am,
                                              int64_t* __restrict__ exp_vals,
                                              int64_t* __restrict__ sum,
                                              long long P, long long Sk, int T,
                                              long long S, long long cthr,
                                              int nbits, int rounds, int preshift,
                                              int tpr, long long hS, long long Bm,
                                              long long mq, long long past_q,
                                              unsigned long long seed_ltz,
                                              unsigned long long seed_exp,
                                              bool causal,
                                              const int64_t* __restrict__
                                                  starts,
                                              const int64_t* __restrict__
                                                  device_seeds,
                                              long long seed_offset,
                                              long long row_lo, long long row_hi) {
    MaskBlock<RNG> mblk;
    softmax_exp_sum_masked_body<LANES, TREE, AMASK, AMFREE, RNG, EXPT>(
        mblk, x, mx, am, exp_vals, sum, P, Sk, T, S, cthr, nbits, rounds, preshift,
        tpr, hS, Bm, mq, past_q, seed_ltz, seed_exp, causal, starts,
        device_seeds, seed_offset, row_lo, row_hi);
}

#ifdef MASKEDML_ENABLE_HW_LOWERING
template <bool AMASK, int AMFREE, class RNG>
__device__ __forceinline__ void softmax_exp_sum_masked_e2_body(
        const MaskBlock<RNG>& mblk,
        const int64_t* __restrict__ x,
        const int64_t* __restrict__ mx,
        const int64_t* __restrict__ am,
        int64_t* __restrict__ exp_vals,
        int64_t* __restrict__ sum,
        long long P, long long Sk, int T,
        long long S, long long cthr,
        int nbits, int preshift,
        long long hS, long long Bm,
        long long mq, long long past_q,
        unsigned long long seed_ltz,
        unsigned long long seed_exp,
        bool causal,
        const int64_t* __restrict__ starts,
        const int64_t* __restrict__ device_seeds,
        long long seed_offset,
        long long row_lo, long long row_hi) {
    if (device_seeds != nullptr) {
        seed_ltz = (u64)device_seeds[seed_offset];
        seed_exp = (u64)device_seeds[seed_offset + 1];
    }
    const long long i = row_lo + (long long)blockIdx.x;
    if (i >= row_hi) return;
    const u64 mx0 = (u64)mx[i];
    const u64 mx1 = (u64)mx[i + P];
    long long amr0 = 0, amr1 = 0;
    if constexpr (AMASK) {
        const long long amrow = (i / hS) * mq + (i % mq);
        amr0 = amrow * Sk;
        amr1 = (amrow + Bm * mq) * Sk;
    }
    int sk_eff = (int)Sk;
    int lo_i = 0;
    if constexpr (AMASK || AMFREE != 0) {
        if (causal && mq > 1) {
            sk_eff = (int)((past_q >= 0 ? past_q : (Sk - mq)) + (i % mq) + 1);
            if (starts != nullptr && hS > 0) {
                long long lo_ll = starts[i / hS];
                const long long eye = (long long)sk_eff - 1LL;
                if (lo_ll > eye) lo_ll = eye;
                if (lo_ll < 0) lo_ll = 0;
                lo_i = (int)lo_ll;
            }
        }
    }

    const int lgS = __ffsll((unsigned long long)S) - 1;
    const long long row0 = i * Sk;
    const long long row1 = (i + P) * Sk;
    const u64 seed_exp_ts = seed_exp ^ ts::TS_SEED_DOMAIN;
    u64 p0 = 0, p1 = 0;

    const int pair_lo = (lo_i + 1) >> 1;
    const int pair_hi = sk_eff >> 1;
    #pragma unroll 1
    for (int p = pair_lo + (int)threadIdx.x; p < pair_hi; p += 256) {
        const int f = p << 1;
        ulonglong2 xv0 = *reinterpret_cast<const ulonglong2*>(x + row0 + f);
        ulonglong2 xv1 = *reinterpret_cast<const ulonglong2*>(x + row1 + f);
        if constexpr (AMASK) {
            ulonglong2 amv0 = *reinterpret_cast<const ulonglong2*>(am + amr0 + f);
            ulonglong2 amv1 = *reinterpret_cast<const ulonglong2*>(am + amr1 + f);
            xv0.x += amv0.x; xv0.y += amv0.y;
            xv1.x += amv1.x; xv1.y += amv1.y;
        }
        const u64 s0a = xv0.x - mx0, s1a = xv1.x - mx1;
        const u64 s0b = xv0.y - mx0, s1b = xv1.y - mx1;
        u64 y0a, y1a, y0b, y1b, o0, o1;
        RNG sta, stca, stb, stcb;
        {
            u64 m0a, m1a;
            ltz1_plain_tree<RNG>(mblk,
                (u64)((long long)((u64)0 - s0a - (u64)cthr) >> preshift),
                (u64)((long long)((u64)0 - s1a) >> preshift),
                nbits, seed_ltz, row0 + f, &m0a, &m1a);
            mask_init(&sta,  mblk, seed_exp,    (unsigned long long)(row0 + f), 0);
            mask_init(&stca, mblk, seed_exp_ts, (unsigned long long)(row0 + f), 0);
            ts::ts_biased(&stca, s0a, s1a, T, &y0a, &y1a); y0a += (u64)S;
            pini_mul1(&sta, y0a, y1a, m0a, m1a, &o0, &o1); y0a = o0; y1a = o1;
        }
        {
            u64 m0b, m1b;
            ltz1_plain_tree<RNG>(mblk,
                (u64)((long long)((u64)0 - s0b - (u64)cthr) >> preshift),
                (u64)((long long)((u64)0 - s1b) >> preshift),
                nbits, seed_ltz, row0 + f + 1, &m0b, &m1b);
            mask_init(&stb,  mblk, seed_exp,    (unsigned long long)(row0 + f + 1), 0);
            mask_init(&stcb, mblk, seed_exp_ts, (unsigned long long)(row0 + f + 1), 0);
            ts::ts_biased(&stcb, s0b, s1b, T, &y0b, &y1b); y0b += (u64)S;
            pini_mul1(&stb, y0b, y1b, m0b, m1b, &o0, &o1); y0b = o0; y1b = o1;
        }
        #pragma unroll 1
        for (int t = 0; t < T; ++t) {
            pini_mul1(&sta, y0a, y1a, y0a, y1a, &o0, &o1);
            ts::ts_nonneg(&stca, o0, o1, lgS, &y0a, &y1a);
            pini_mul1(&stb, y0b, y1b, y0b, y1b, &o0, &o1);
            ts::ts_nonneg(&stcb, o0, o1, lgS, &y0b, &y1b);
        }
        *reinterpret_cast<ulonglong2*>(exp_vals + row0 + f) = make_ulonglong2(y0a, y0b);
        *reinterpret_cast<ulonglong2*>(exp_vals + row1 + f) = make_ulonglong2(y1a, y1b);
        p0 += y0a + y0b;
        p1 += y1a + y1b;
    }
    if constexpr (AMASK || AMFREE != 0) {
        int solo_f = -1;
        if ((sk_eff & 1) != 0 && threadIdx.x == 0) solo_f = sk_eff - 1;
        else if ((lo_i & 1) != 0 && threadIdx.x == 1) solo_f = lo_i;
        if (solo_f >= 0) {
            const int f = solo_f;
            u64 xv0 = (u64)x[row0 + f];
            u64 xv1 = (u64)x[row1 + f];
            if constexpr (AMASK) {
                xv0 += (u64)am[amr0 + f];
                xv1 += (u64)am[amr1 + f];
            }
            const u64 sub0 = xv0 - mx0;
            const u64 sub1 = xv1 - mx1;
            u64 y0, y1, o0, o1;
            u64 m0, m1;
            ltz1_plain_tree<RNG>(mblk,
                (u64)((long long)((u64)0 - sub0 - (u64)cthr) >> preshift),
                (u64)((long long)((u64)0 - sub1) >> preshift),
                nbits, seed_ltz, row0 + f, &m0, &m1);
            RNG st, stc;
            mask_init(&st,  mblk, seed_exp,    (unsigned long long)(row0 + f), 0);
            mask_init(&stc, mblk, seed_exp_ts, (unsigned long long)(row0 + f), 0);
            ts::ts_biased(&stc, sub0, sub1, T, &y0, &y1);
            y0 += (u64)S;
            pini_mul1(&st, y0, y1, m0, m1, &o0, &o1);
            y0 = o0; y1 = o1;
            #pragma unroll 1
            for (int t = 0; t < T; ++t) {
                pini_mul1(&st, y0, y1, y0, y1, &o0, &o1);
                ts::ts_nonneg(&stc, o0, o1, lgS, &y0, &y1);
            }
            exp_vals[row0 + f] = (int64_t)y0;
            exp_vals[row1 + f] = (int64_t)y1;
            p0 += y0;
            p1 += y1;
        }
        if (causal && sk_eff < (int)Sk) {
            for (int f = sk_eff + (int)threadIdx.x; f < (int)Sk; f += 256) {
                exp_vals[row0 + f] = 0;
                exp_vals[row1 + f] = 0;
            }
        }
        if (causal && lo_i > 0) {
            for (int f = (int)threadIdx.x; f < lo_i; f += 256) {
                exp_vals[row0 + f] = 0;
                exp_vals[row1 + f] = 0;
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        p0 += __shfl_xor_sync(0xffffffffu, p0, off);
        p1 += __shfl_xor_sync(0xffffffffu, p1, off);
    }
    __shared__ u64 ws0[8];
    __shared__ u64 ws1[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) { ws0[warp] = p0; ws1[warp] = p1; }
    __syncthreads();
    if (warp == 0) {
        p0 = (lane < 8) ? ws0[lane] : 0ULL;
        p1 = (lane < 8) ? ws1[lane] : 0ULL;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            p0 += __shfl_xor_sync(0xffffffffu, p0, off);
            p1 += __shfl_xor_sync(0xffffffffu, p1, off);
        }
        if (lane == 0) {
            sum[i] = (int64_t)p0;
            sum[i + P] = (int64_t)p1;
        }
    }
}

template <bool AMASK, int AMFREE, class RNG>
__global__ void softmax_exp_sum_masked_e2_kernel(
        const int64_t* __restrict__ x, const int64_t* __restrict__ mx,
        const int64_t* __restrict__ am, int64_t* __restrict__ exp_vals,
        int64_t* __restrict__ sum, long long P, long long Sk, int T,
        long long S, long long cthr, int nbits, int preshift,
        long long hS, long long Bm, long long mq, long long past_q,
        unsigned long long seed_ltz, unsigned long long seed_exp, bool causal,
        const int64_t* __restrict__ starts,
        const int64_t* __restrict__ device_seeds, long long seed_offset,
        long long row_lo, long long row_hi) {
    MaskBlock<RNG> mblk;
    softmax_exp_sum_masked_e2_body<AMASK, AMFREE, RNG>(
        mblk, x, mx, am, exp_vals, sum, P, Sk, T, S, cthr, nbits, preshift,
        hS, Bm, mq, past_q, seed_ltz, seed_exp, causal, starts, device_seeds,
        seed_offset, row_lo, row_hi);
}
#endif

#ifdef MASKEDML_ENABLE_HWFIFO
template <int LANES, bool TREE, bool AMASK, int AMFREE, class RNG, int EXPT = 0>
__global__ void __launch_bounds__(256, HwFifoSmMinBlocks<LANES, TREE, AMASK>::value)
softmax_exp_sum_masked_hwfifo_kernel(const int64_t* __restrict__ x,
                                     const int64_t* __restrict__ mx,
                                     const int64_t* __restrict__ am,
                                     int64_t* __restrict__ exp_vals,
                                     int64_t* __restrict__ sum,
                                     long long P, long long Sk, int T,
                                     long long S, long long cthr,
                                     int nbits, int rounds, int preshift,
                                     int tpr, long long hS, long long Bm,
                                     long long mq, long long past_q,
                                     unsigned long long seed_ltz,
                                     unsigned long long seed_exp,
                                     bool causal,
                                     const int64_t* __restrict__ starts,
                                     const int64_t* __restrict__ device_seeds,
                                     long long seed_offset,
                                     long long row_lo, long long row_hi) {
    MaskBlock<RNG> mblk;
    softmax_exp_sum_masked_body<LANES, TREE, AMASK, AMFREE, RNG, EXPT>(
        mblk, x, mx, am, exp_vals, sum, P, Sk, T, S, cthr, nbits, rounds, preshift,
        tpr, hS, Bm, mq, past_q, seed_ltz, seed_exp, causal, starts,
        device_seeds, seed_offset, row_lo, row_hi);
}
#endif

template <bool TREE, bool AMASK, class RNG, int EXPT = 0>
__device__ __forceinline__ void softmax_exp_sum_decode_splitrow_body(
                                       const MaskBlock<RNG>& mblk,
                                       const int64_t* __restrict__ x,
                                       const int64_t* __restrict__ mx,
                                       const int64_t* __restrict__ am,
                                       int64_t* __restrict__ exp_vals,
                                       int64_t* __restrict__ part_sum,
                                       long long P, long long Sk, int T,
                                       long long S, long long cthr,
                                       int nbits, int preshift,
                                       long long hS, long long Bm, long long mq,
                                       int splits,
                                       unsigned long long seed_ltz,
                                       unsigned long long seed_exp,
                                       const int64_t* __restrict__ device_seeds,
                                       long long seed_offset) {
    if (device_seeds != nullptr) {
        seed_ltz = (u64)device_seeds[seed_offset];
        seed_exp = (u64)device_seeds[seed_offset + 1];
    }
    __shared__ u64 ws0[8];
    __shared__ u64 ws1[8];

    const long long bid = (long long)blockIdx.x;
    const long long i = bid / (long long)splits;
    const int sp = (int)(bid % (long long)splits);
    if (i >= P) return;

    const int chunk = (int)((Sk + (long long)splits - 1LL) / (long long)splits);
    const int f0 = sp * chunk;
    const int f1 = (f0 + chunk < (int)Sk) ? (f0 + chunk) : (int)Sk;
    const long long row0 = i * Sk;
    const long long row1 = (i + P) * Sk;

    const u64 mx0 = (u64)mx[i];
    const u64 mx1 = (u64)mx[i + P];
    long long amr0 = 0, amr1 = 0;
    if constexpr (AMASK) {
        const long long amrow = (i / hS) * mq + (i % mq);
        amr0 = amrow * Sk;
        amr1 = (amrow + Bm * mq) * Sk;
    }
    const int lgS = __ffsll((unsigned long long)S) - 1;
    u64 p0 = 0, p1 = 0;

    for (int f = f0 + (int)threadIdx.x; f < f1; f += (int)blockDim.x) {
        const long long idx0 = row0 + f;
        const long long idx1 = row1 + f;
        u64 xv0 = (u64)x[idx0];
        u64 xv1 = (u64)x[idx1];
        if constexpr (AMASK) {
            xv0 += (u64)am[amr0 + f];
            xv1 += (u64)am[amr1 + f];
        }
        const u64 sub0 = xv0 - mx0;
        const u64 sub1 = xv1 - mx1;
        const u64 a0 = (u64)((long long)((u64)0 - sub0 - (u64)cthr) >> preshift);
        const u64 a1 = (u64)((long long)((u64)0 - sub1) >> preshift);
        u64 y0 = sub0, y1 = sub1;
        sm_short::stream_t<RNG> st;
        sm_short::open<RNG>(&st, mblk, seed_exp, (u64)idx0);
        sm_short::exp32<RNG, EXPT>(&st, a0, a1, sub0, sub1, S, lgS, &y0, &y1);
        exp_vals[idx0] = (int64_t)y0;
        exp_vals[idx1] = (int64_t)y1;
        p0 += y0;
        p1 += y1;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        p0 += __shfl_xor_sync(0xffffffffu, p0, off);
        p1 += __shfl_xor_sync(0xffffffffu, p1, off);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    if (nwarps == 1) {
        if (lane == 0) {
            part_sum[i * (long long)splits + sp] = (int64_t)p0;
            part_sum[(i + P) * (long long)splits + sp] = (int64_t)p1;
        }
    } else {
        if (lane == 0) { ws0[warp] = p0; ws1[warp] = p1; }
        __syncthreads();
        if (warp == 0) {
            p0 = (lane < nwarps) ? ws0[lane] : 0ULL;
            p1 = (lane < nwarps) ? ws1[lane] : 0ULL;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                p0 += __shfl_xor_sync(0xffffffffu, p0, off);
                p1 += __shfl_xor_sync(0xffffffffu, p1, off);
            }
            if (lane == 0) {
                part_sum[i * (long long)splits + sp] = (int64_t)p0;
                part_sum[(i + P) * (long long)splits + sp] = (int64_t)p1;
            }
        }
    }
}

template <bool TREE, bool AMASK, class RNG, int EXPT = 0>
__global__ void softmax_exp_sum_decode_splitrow_kernel(
        const int64_t* __restrict__ x, const int64_t* __restrict__ mx,
        const int64_t* __restrict__ am, int64_t* __restrict__ exp_vals,
        int64_t* __restrict__ part_sum, long long P, long long Sk, int T,
        long long S, long long cthr, int nbits, int preshift,
        long long hS, long long Bm, long long mq, int splits,
        unsigned long long seed_ltz, unsigned long long seed_exp,
        const int64_t* __restrict__ device_seeds, long long seed_offset) {
    MaskBlock<RNG> mblk;
    softmax_exp_sum_decode_splitrow_body<TREE, AMASK, RNG, EXPT>(
        mblk, x, mx, am, exp_vals, part_sum, P, Sk, T, S, cthr, nbits, preshift,
        hS, Bm, mq, splits, seed_ltz, seed_exp, device_seeds, seed_offset);
}

#ifdef MASKEDML_ENABLE_HWFIFO
template <bool TREE, bool AMASK, class RNG, int EXPT = 0>
__global__ void __launch_bounds__(256, HwFifoSmMinBlocks<1, TREE, AMASK>::value)
softmax_exp_sum_decode_splitrow_hwfifo_kernel(
        const int64_t* __restrict__ x, const int64_t* __restrict__ mx,
        const int64_t* __restrict__ am, int64_t* __restrict__ exp_vals,
        int64_t* __restrict__ part_sum, long long P, long long Sk, int T,
        long long S, long long cthr, int nbits, int preshift,
        long long hS, long long Bm, long long mq, int splits,
        unsigned long long seed_ltz, unsigned long long seed_exp,
        const int64_t* __restrict__ device_seeds, long long seed_offset) {
    MaskBlock<RNG> mblk;
    softmax_exp_sum_decode_splitrow_body<TREE, AMASK, RNG, EXPT>(
        mblk, x, mx, am, exp_vals, part_sum, P, Sk, T, S, cthr, nbits, preshift,
        hS, Bm, mq, splits, seed_ltz, seed_exp, device_seeds, seed_offset);
}
#endif

static __global__ void softmax_exp_sum_splitrow_reduce_kernel(
        const int64_t* __restrict__ part,
        int64_t* __restrict__ sum,
        long long P, int splits) {
    const long long i = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (i >= P) return;
    u64 s0 = 0, s1 = 0;
    for (int sp = 0; sp < splits; ++sp) {
        s0 += (u64)part[i * (long long)splits + sp];
        s1 += (u64)part[(i + P) * (long long)splits + sp];
    }
    sum[i] = (int64_t)s0;
    sum[i + P] = (int64_t)s1;
}

template <class RNGSEL>
void softmax_exp_sum_masked_launch_rng(const int64_t* x, const int64_t* mx,
                                   const int64_t* am,
                                   int64_t* exp_vals, int64_t* sum,
                                   long long P, long long Sk, int T, long long S,
                                   long long cthr, int nbits, int lanes,
                                   int rounds, int preshift, bool tree,
                                   long long hS, long long mq, long long past_q,
                                   unsigned long long seed_ltz,
                                   unsigned long long seed_exp, bool causal,
                                   const int64_t* starts,
                                   const int64_t* device_seeds,
                                   long long seed_offset,
                                   cudaStream_t stream,
                                   int64_t* part_sum = nullptr) {
    long long words_per_row = (Sk + lanes - 1) / lanes;
    int tpr_cap = 256;
    int tpr = 1;
    while (tpr < words_per_row && tpr < tpr_cap) tpr <<= 1;
    int threads = 256;
    if (threads < tpr) threads = tpr;
    const int rows_per_block = threads / tpr;
    long long blocks = (P + rows_per_block - 1) / rows_per_block;
    long long row_lo = 0, row_hi = P;
    const long long Bm = (am != nullptr && hS > 0) ? P / hS : 0;
    TORCH_CHECK(tree && S >= 2 && S <= (1LL << ts::TS1_MAX_K) && (S & (S - 1)) == 0 &&
                    ((lanes == 1 && nbits == 32 && T == 8) || (lanes == 8 && T == 3 && am == nullptr && !causal)),
                "softmax_exp_sum_masked: a power-of-two scale, and 32-bit comparisons with T = 8 or, without a mask, packed 8-bit ones with T = 3");

    if (!causal && lanes == 1 && P > 0 && P <= 64 &&
        Sk >= 512 && starts == nullptr && part_sum != nullptr) {
        int splits = (Sk >= 4096) ? 16 : (Sk >= 2048) ? 8 : (Sk >= 1024) ? 4 : 2;
        const long long chunk = (Sk + (long long)splits - 1LL) / (long long)splits;
        int tpb_sr = 256;
        while (tpb_sr > 32 && (tpb_sr >> 1) >= chunk) tpb_sr >>= 1;
        const size_t smem_sr = mask_smem<RNGSEL>::words * sizeof(unsigned int);
        const unsigned int g1 = (unsigned int)(P * (long long)splits);
        const unsigned int g2 = (unsigned int)((P + 31LL) / 32LL);
        #ifdef MASKEDML_ENABLE_HWFIFO
        #define SM_SR_LAUNCH(AM)                                             \
            do {                                                                 \
                if constexpr (std::is_same<RNGSEL, HwFifoStream>::value) {       \
                    softmax_exp_sum_decode_splitrow_hwfifo_kernel<true, AM, RNGSEL, 8>\
                        <<<g1, tpb_sr, smem_sr, stream>>>(                       \
                        x, mx, am, exp_vals, part_sum, P, Sk, T, S, cthr,        \
                        nbits, preshift, hS, Bm, mq, splits, seed_ltz, seed_exp, \
                        device_seeds, seed_offset);                              \
                } else {                                                         \
                    softmax_exp_sum_decode_splitrow_kernel<true, AM, RNGSEL, 8>       \
                        <<<g1, tpb_sr, smem_sr, stream>>>(                       \
                        x, mx, am, exp_vals, part_sum, P, Sk, T, S, cthr,        \
                        nbits, preshift, hS, Bm, mq, splits, seed_ltz, seed_exp, \
                        device_seeds, seed_offset);                              \
                }                                                                \
                softmax_exp_sum_splitrow_reduce_kernel<<<g2, 32, 0, stream>>>(   \
                    part_sum, sum, P, splits);                                   \
            } while (0)
        #else
        #define SM_SR_LAUNCH(AM)                                             \
            do {                                                                 \
                softmax_exp_sum_decode_splitrow_kernel<true, AM, RNGSEL, 8>           \
                    <<<g1, tpb_sr, smem_sr, stream>>>(                           \
                    x, mx, am, exp_vals, part_sum, P, Sk, T, S, cthr,            \
                    nbits, preshift, hS, Bm, mq, splits, seed_ltz, seed_exp,     \
                    device_seeds, seed_offset);                                  \
                softmax_exp_sum_splitrow_reduce_kernel<<<g2, 32, 0, stream>>>(   \
                    part_sum, sum, P, splits);                                   \
            } while (0)
        #endif
        if (am != nullptr) SM_SR_LAUNCH(true); else SM_SR_LAUNCH(false);
        #undef SM_SR_LAUNCH
        return;
    }
#ifdef MASKEDML_ENABLE_HW_LOWERING
    if constexpr (std::is_same<RNGSEL, HwFifoStream>::value) {
        const char* e2_env = MASKEDML_KNOB_STR_GET(_kn_maskedml_sm_hw_e2, "MASKEDML_SM_HW_E2");
        if (e2_env && atoi(e2_env) != 0 && lanes == 1 && tpr == 256 && (Sk & 1LL) == 0 &&
            (((uintptr_t)x | (uintptr_t)exp_vals | (uintptr_t)am) & 15u) == 0u) {
            const size_t smem_e2 = mask_smem<RNGSEL>::words * sizeof(unsigned int);
            #define SM_E2_LAUNCH(AM, AF)                                               \
                softmax_exp_sum_masked_e2_kernel<AM, AF, RNGSEL>                       \
                    <<<(unsigned int)blocks, 256, smem_e2, stream>>>(                  \
                    x, mx, am, exp_vals, sum, P, Sk, T, S, cthr, nbits, preshift,      \
                    hS, Bm, mq, past_q, seed_ltz, seed_exp, causal, starts,            \
                    device_seeds, seed_offset, row_lo, row_hi)
            if (am != nullptr) SM_E2_LAUNCH(true, 0);
            else if (causal)   SM_E2_LAUNCH(false, 1);
            else               SM_E2_LAUNCH(false, 0);
            #undef SM_E2_LAUNCH
            return;
        }
    }
#endif
    #ifdef MASKEDML_ENABLE_HWFIFO
    #define SOFTMAX_MASKED_LAUNCH(L, AM, AF, ET)                    \
        do {                                                                     \
            if constexpr (std::is_same<RNGSEL, HwFifoStream>::value) {             \
                softmax_exp_sum_masked_hwfifo_kernel<L, true, AM, AF, RNGSEL, ET>        \
                    <<<(unsigned int)blocks, threads, smem, stream>>>(           \
                    x, mx, am, exp_vals, sum, P, Sk, T, S, cthr, nbits, rounds,  \
                    preshift, tpr, hS, Bm, mq, past_q, seed_ltz, seed_exp,       \
                    causal, starts, device_seeds, seed_offset, row_lo, row_hi);  \
            } else {                                                             \
                softmax_exp_sum_masked_kernel<L, true, AM, AF, RNGSEL, ET>               \
                    <<<(unsigned int)blocks, threads, smem, stream>>>(           \
                    x, mx, am, exp_vals, sum, P, Sk, T, S, cthr, nbits, rounds,  \
                    preshift, tpr, hS, Bm, mq, past_q, seed_ltz, seed_exp,       \
                    causal, starts, device_seeds, seed_offset, row_lo, row_hi);  \
            }                                                                    \
        } while (0)
    #else
    #define SOFTMAX_MASKED_LAUNCH(L, AM, AF, ET)                    \
        softmax_exp_sum_masked_kernel<L, true, AM, AF, RNGSEL, ET>                       \
            <<<(unsigned int)blocks, threads, smem, stream>>>(                   \
            x, mx, am, exp_vals, sum, P, Sk, T, S, cthr, nbits, rounds,          \
            preshift, tpr, hS, Bm, mq, past_q, seed_ltz, seed_exp, causal, starts, \
            device_seeds, seed_offset, row_lo, row_hi)
    #endif
    const size_t smem = mask_smem<RNGSEL>::words * sizeof(unsigned int);
    if (lanes == 8)         SOFTMAX_MASKED_LAUNCH(8, false, 0, 3);
    else if (am != nullptr) SOFTMAX_MASKED_LAUNCH(1, true, 0, 8);
    else if (causal)        SOFTMAX_MASKED_LAUNCH(1, false, 1, 8);
    else                    SOFTMAX_MASKED_LAUNCH(1, false, 0, 8);
    #undef SOFTMAX_MASKED_LAUNCH
}

template <class RNGSEL>
void softmax_normalize_launch_rng(const int64_t* exp_vals, const int64_t* rec,
                              int64_t* out, long long P, long long Sk, long long S,
                              unsigned long long seed,
                              const int64_t* device_seeds, long long seed_offset,
                              cudaStream_t stream) {
    TORCH_CHECK(S >= 2 && S <= (1LL << ts::TS1_MAX_K) && (S & (S - 1)) == 0,
                "softmax_normalize: the TS rescale needs a power-of-two scale (got ", S, ")");
    if (P <= 0 || Sk <= 0) return;
    constexpr int G = sm_norm_group<RNGSEL>::value;
    long long R = (Sk + G * 256 - 1) / (G * 256);
    while (P * R < 96 && R * G * 64 < Sk) R <<= 1;
    const int W = (int)((Sk + R * G * 32 - 1) / (R * G * 32)) * 32;
    const long long chunks = P * ((Sk + G * W - 1) / (G * W));
    int Q = 256 / W;
    while (Q > 1 && chunks < 256LL * Q) --Q;
    softmax_normalize_kernel<RNGSEL, G><<<dim3((unsigned int)((chunks + Q - 1) / Q)), dim3(W, Q),
                                          mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
        exp_vals, rec, out, P, Sk, S, seed, device_seeds, seed_offset);
}

static const int SM_B128_TAPE = 80;                                        // words
static const int SM_B128_ROW = 2 * 128 + 2 * 64 + SM_B128_TAPE / 2;

namespace sm_short {
// Truncation of a nonnegative value with two words, 30 <= k <= 61
template <class ST>
__device__ __forceinline__ void ts2_nonneg_st(ST* st, u64 x0, u64 x1, int k, u64* q0, u64* q1) {
    if constexpr (mask_hw_lowered<ST>::value) ts::ts_nonneg(st, x0, x1, k, q0, q1);
    else {
        const unsigned int w0 = curand(st), w1 = curand(st);
        maskedml::pshort::ts2_core((u64)x0, (u64)(0ULL - x1), k, w0, w1, q0, q1);
    }
}

template <class ST>
__device__ __forceinline__ Share recip_np2(ST* st, u64 v0, u64 v1, long long KC, long long K3, long long K2, long long K1, long long K0,
                                           int log2S, int newton, long long rnd) {
    Share B = a2b(st, v0, v1, 6, 6);
    #pragma unroll
    for (int rr = 0; rr < 6; ++rr) {
        const int d = 1 << rr;
        const Share Bs{(u64)((int64_t)B.s0 >> d), (u64)((int64_t)B.s1 >> d)};
        const Share aa = pini_and(st, B, Bs);
        B.s0 = B.s0 ^ Bs.s0 ^ aa.s0;
        B.s1 = B.s1 ^ Bs.s1 ^ aa.s1;
    }
    const u64 z0 = B.s0 ^ (u64)((int64_t)B.s0 >> 1);
    const u64 z1 = B.s1 ^ (u64)((int64_t)B.s1 >> 1);
    u64 rev0, rev1, wr0, wr1;
    word_b2a(st, __brevll(z0) >> 1, __brevll(z1) >> 1, &rev0, &rev1);
    word_b2a(st, (u64)__brev((unsigned int)z0), (u64)__brev((unsigned int)z1), &wr0, &wr1);
    u64 t0, t1, uu0, uu1;
    pini_mul1(st, v0, v1, rev0, rev1, &t0, &t1);
    ts2_nonneg_st(st, t0, t1, 47, &uu0, &uu1);
    const u64 w0 = uu0 - (u64)KC;
    const u64 w1 = uu1;
    u64 q0 = w0 * (u64)K3 + (u64)K2;
    u64 q1 = w1 * (u64)K3;
    ts::ts1_biased_st(st, q0, q1, log2S, &q0, &q1);
    u64 p0, p1;
    pini_mul1(st, w0, w1, q0, q1, &p0, &p1);
    ts::ts1_biased_st(st, p0, p1, log2S, &p0, &p1);
    p0 += (u64)K1;
    u64 c0, c1, chat0, chat1;
    pini_mul1(st, w0, w1, p0, p1, &c0, &c1);
    ts::ts1_biased_st(st, c0, c1, log2S, &chat0, &chat1);
    chat0 += (u64)K0;
    if (newton != 0) {
        u64 a0, a1, c20, c21, c2u0, c2u1;
        pini_mul1(st, chat0, chat1, chat0, chat1, &a0, &a1);
        ts::ts1_biased_st(st, a0, a1, log2S, &c20, &c21);
        pini_mul1(st, c20, c21, uu0, uu1, &a0, &a1);
        ts::ts1_biased_st(st, a0, a1, log2S, &c2u0, &c2u1);
        chat0 = 2 * chat0 - c2u0;
        chat1 = 2 * chat1 - c2u1;
    }
    u64 r0, r1, y0, y1;
    pini_mul1(st, chat0, chat1, wr0, wr1, &r0, &r1);
    r0 += (u64)rnd;
    ts::ts1_nonneg_st(st, r0, r1, 16, &y0, &y1);
    return Share{y0, y1};
}

}  // namespace sm_short

template <class RNG, int EXPT>
__device__ __forceinline__ void sm_bert128_short_body(
        const MaskBlock<RNG>& mblk, u64* s_base, const int64_t* __restrict__ x, int64_t* __restrict__ exp_vals, int64_t* __restrict__ rec,
        long long P, long long S, long long cthr, int amax_preshift, int sm_preshift,
        long long KC, long long K3, long long K2, long long K1, long long K0, int log2S, int newton, long long rnd, u64 seed) {
    constexpr int SK = 128;
    constexpr bool HW = mask_is_hwfifo<RNG>::value;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const long long i = (long long)blockIdx.x * 4 + (long long)warp;
    if (i >= P) return;
    u64* const orig0 = s_base + warp * SM_B128_ROW;
    u64* const orig1 = orig0 + SK;
    u64* const cur0 = orig1 + SK;
    u64* const cur1 = cur0 + SK / 2;
    unsigned int* const tape = (unsigned int*)(cur1 + SK / 2);
    const long long row0 = i * SK, row1 = (i + P) * SK;
    #pragma unroll
    for (int f = lane; f < SK; f += 32) {
        orig0[f] = (u64)x[row0 + f];
        orig1[f] = (u64)x[row1 + f];
    }
    __syncwarp();

    sm_short::stream_t<RNG> st;
    sm_short::open<RNG>(&st, mblk, seed, (u64)i * 32ULL + (u64)lane);

    // Maximum of the pairs (f, f + half)
    const auto pair = [&](const u64* a0, const u64* a1, int f, int half) {
        const auto body = [&](auto* ws) {
            const u64 v0 = a0[f], v1 = a1[f];
            const u64 d0 = v0 - a0[f + half];
            const u64 d1 = v1 - a1[f + half];
            const Share m = ltz_st<8>(ws, (u64)((long long)d0 >> amax_preshift), (u64)((long long)d1 >> amax_preshift));
            u64 o0, o1;
            pini_mul1(ws, m.s0, m.s1, (u64)0 - d0, (u64)0 - d1, &o0, &o1);
            cur0[f] = v0 + o0;
            cur1[f] = v1 + o1;
        };
        if constexpr (HW) {
            if (f < half) body(&st);
        } else {
            RegStream<5> ws;
            ws.i = 0;
            #pragma unroll
            for (int j = 0; j < 5; ++j) ws.w[j] = curand(&st);
            if (f < half) body(&ws);
            else if (half == 16) {
                #pragma unroll
                for (int j = 0; j < 5; ++j) tape[(f - 16) * 5 + j] = ws.w[j];
            }
        }
    };
    pair(orig0, orig1, lane, 64);
    pair(orig0, orig1, lane + 32, 64);
    __syncwarp();
    #pragma unroll
    for (int half = 32; half > 0; half >>= 1) {
        pair(cur0, cur1, lane, half);
        __syncwarp();
    }
    const u64 mx0 = cur0[0], mx1 = cur1[0];

    // Exponential function and sum of the row
    u64 sum0 = 0, sum1 = 0;
    const auto elem = [&](int f) {
        const u64 sub0 = pini_sub_pin(orig0[f], mx0);
        const u64 sub1 = pini_sub_pin(orig1[f], mx1);
        const u64 a0 = (u64)((long long)((u64)0 - sub0 - (u64)cthr) >> sm_preshift);
        const u64 a1 = (u64)((long long)((u64)0 - sub1) >> sm_preshift);
        const int lgS = __ffsll((unsigned long long)S) - 1;
        u64 y0, y1;
        if constexpr (HW) {
            const Share m = ltz_st<8>(&st, a0, a1);
            sm_short::exp8_tail<RNG, EXPT>(&st, 0u, m, sub0, sub1, S, lgS, &y0, &y1);
        } else {
            static_assert(EXPT + 3 <= 9, "sign8 uses the bits 0-22 of its word, the truncation EXPT + 3 bits from 23 on");
            const unsigned int w = curand(&st);
            const u64 rr = random_u64(&st);
            const maskedml::pshort::Share64 m = maskedml::pshort::signs_to_arith1(
                maskedml::pshort::sign8((unsigned int)a0 & 0xFFu, (unsigned int)a1 & 0xFFu, w), rr);
            sm_short::exp8_tail<RNG, EXPT>(&st, w >> 23, Share{m.s0, m.s1}, sub0, sub1, S, lgS, &y0, &y1);
        }
        exp_vals[row0 + f] = (int64_t)y0;
        exp_vals[row1 + f] = (int64_t)y1;
        sum0 += y0;
        sum1 += y1;
    };
    if constexpr (!HW && mask_block_words<RNG>::value == 16) {
        #pragma unroll
        for (int f = 0; f < SK; f += 32) elem(lane + f);
    } else {
        sm_short::at_block_edge(&st);
        #pragma unroll 1
        for (int f = 0; f < SK; f += 64) {
            elem(lane + f);
            elem(lane + f + 32);
            sm_short::at_block_edge(&st);                   // 28 words a turn
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, off);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, off);
    }
    if (lane == 0) {
        Share r;
        if constexpr (HW) r = sm_short::recip_np2(&st, sum0, sum1, KC, K3, K2, K1, K0, log2S, newton, rnd);
        else {
            BufStreamS<1> tp{tape};
            r = sm_short::recip_np2(&tp, sum0, sum1, KC, K3, K2, K1, K0, log2S, newton, rnd);
        }
        rec[i] = (int64_t)r.s0;
        rec[i + P] = (int64_t)r.s1;
    }
}

template <int LANES, bool TREE, class RNG, int EXPT = 0>
__global__ void softmax_bert128_fused_kernel(
        const int64_t* __restrict__ x,
        int64_t* __restrict__ exp_vals,
        int64_t* __restrict__ rec,
        long long P, int T, long long S, long long cthr,
        int amax_nbits, int amax_rounds, int amax_preshift,
        int sm_nbits, int sm_rounds, int sm_preshift,
        long long KC, long long K3, long long K2, long long K1, long long K0,
        int log2S, int newton, long long rnd,
        const __grid_constant__ Bert128SoftmaxSeeds hs,
        const int64_t* __restrict__ dseeds, long long soff) {
    MaskBlock<RNG> mblk;
    extern __shared__ unsigned int smem_raw[];
    u64* s_base = (u64*)(smem_raw + mask_smem<RNG>::words);
    sm_bert128_short_body<RNG, EXPT>(mblk, s_base, x, exp_vals, rec, P, S, cthr, amax_preshift, sm_preshift, KC, K3, K2, K1, K0,
                                     log2S, newton, rnd, b128_seed_at(15, hs, dseeds, soff));
    return;
}

template <class RNGSEL>
void softmax_bert128_fused_launch_rng(
        const int64_t* x, int64_t* exp_vals, int64_t* rec,
        long long P, int T, long long S, long long cthr,
        int amax_nbits, int amax_rounds, int amax_preshift,
        int sm_nbits, int sm_rounds, int sm_preshift,
        int lanes, bool tree,
        long long KC, long long K3, long long K2, long long K1, long long K0,
        int log2S, int newton, long long rnd,
        const unsigned long long* seeds30,
        const int64_t* device_seeds, long long seed_offset,
        cudaStream_t stream) {
    TORCH_CHECK(tree && T == 3 && amax_nbits == 8 && sm_nbits == 8 && S >= 2 && S <= (1LL << ts::TS1_MAX_K) && (S & (S - 1)) == 0 &&
                    log2S >= 1 && log2S <= ts::TS1_MAX_K,
                "softmax_bert128_fused: 8-bit comparisons as a tree, T = 3 and a power-of-two scale");
    (void)lanes;
    Bert128SoftmaxSeeds hs;
    for (int k = 0; k < 30; ++k) hs.s[k] = seeds30[k];
    const unsigned int blocks = (unsigned int)((P + 3LL) / 4LL);
    softmax_bert128_fused_kernel<1, true, RNGSEL, 3>
        <<<blocks, 128, 4u * SM_B128_ROW * sizeof(u64) + (size_t)mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
        x, exp_vals, rec, P, T, S, cthr,
        amax_nbits, amax_rounds, amax_preshift,
        sm_nbits, sm_rounds, sm_preshift,
        KC, K3, K2, K1, K0, log2S, newton, rnd,
        hs, device_seeds, seed_offset);
}

