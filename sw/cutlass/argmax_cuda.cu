// Masked argmax: next token or predicted class
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <stdint.h>
#include "pini_ltz.cuh"
#include "aes_root.cuh"
#include "mask_stream.cuh"

namespace pg = maskedml::pini;
using Share = pg::Share;
using pg::TREE_PLAIN;
using pg::TREE_PACK;

typedef unsigned long long u64;

#define ARGMAX_SENT_VAL (0xC000000000000000ULL)   // -2^62 as a u64 word

static const int ARGMAX_W = 12, ARGMAX_CW = 8;
static const int ARGMAX_MAX = 2048, ARGMAX_HEAD_MAX = 64;
template <class RNG>
__host__ __device__ __forceinline__ int argmax_tape_slots(int n) {
    if (mask_is_hwfifo<RNG>::value) return 0;
    if (mask_block_words<RNG>::value == 4) return n <= 256 ? n : 255;
    return n <= 1024 ? n : 0;
}
template <class RNG, int W>
__host__ __device__ __forceinline__ int argmax_tape_words(int slots) {
    const int bw = mask_block_words<RNG>::value;
    return mask_is_hwfifo<RNG>::value ? 0 : (slots * W + bw - 1) / bw * bw;
}
// The random words of slot e of thread block c
template <class RNG>
__device__ __forceinline__ void argmax_slot_draw(RegStream<ARGMAX_W>* st, const MaskBlock<RNG>& mblk, u64 seed, u64 c, int e) {
    if constexpr (mask_block_words<RNG>::value == 4) {
        const u64 b0 = c * (u64)mask_fill_words<RNG, ARGMAX_W, ARGMAX_MAX>::blocks + 3ull * (u64)e;
        #pragma unroll
        for (int b = 0; b < 3; ++b) {
            RNG r;
            mask_init(&r, mblk, seed, b0 + (u64)b, 0);
            #pragma unroll
            for (int j = 0; j < 4; ++j) st->w[4 * b + j] = curand(&r);
        }
        st->i = 0;
    } else {
        mask_predraw(st, mblk, seed, c * (u64)ARGMAX_MAX + (u64)e, 0);
    }
}

template <class ST>
__device__ __forceinline__ void argmax_pair_st(ST* st, u64* val0, u64* val1, u64* idx0, u64* idx1, int lo, int hi) {
    const u64 d0 = val0[lo] - val0[hi];      // share-local difference lo - hi
    const u64 d1 = val1[lo] - val1[hi];
    const Share m = pg::ltz_st<64>(st, d0, d1);
    u64 o0, o1, p0, p1;
    pg::pini_mul1(st, m.s0, m.s1, (u64)0 - d0, (u64)0 - d1, &o0, &o1);   // b * (hi - lo)
    const u64 e0 = idx0[hi] - idx0[lo];
    const u64 e1 = idx1[hi] - idx1[lo];
    pg::pini_mul1(st, m.s0, m.s1, e0, e1, &p0, &p1);                       // fresh r
    val0[lo] += o0; val1[lo] += o1;
    idx0[lo] += p0; idx1[lo] += p1;
}
template <class RNG>
__device__ __noinline__ void argmax_pair(const unsigned int* w, u64* val0, u64* val1, u64* idx0, u64* idx1, int lo, int hi) {
    RegStream<ARGMAX_W> st;
    #pragma unroll
    for (int j = 0; j < ARGMAX_W; ++j) st.w[j] = w[j];
    st.i = 0;
    argmax_pair_st(&st, val0, val1, idx0, idx1, lo, hi);
}
template <class RNG>
__device__ __noinline__ void argmax_pair_own(MaskBlock<RNG> mblk, u64 seed, u64 c, int e, u64* val0, u64* val1, u64* idx0, u64* idx1,
                                             int lo, int hi) {
    RegStream<ARGMAX_W> st;
    argmax_slot_draw<RNG>(&st, mblk, seed, c, e);
    argmax_pair_st(&st, val0, val1, idx0, idx1, lo, hi);
}
template <class RNG>
__device__ __noinline__ RNG argmax_pair_hw(RNG st, u64* val0, u64* val1, u64* idx0, u64* idx1, int lo, int hi) {
    argmax_pair_st(&st, val0, val1, idx0, idx1, lo, hi);
    return st;
}

template <class RNG>
__device__ __forceinline__ void argmax_fold(const MaskBlock<RNG>& mblk, const unsigned int* tape, int slots, RNG* hw,
                                 u64 seed, u64 c, u64* val0, u64* val1, u64* idx0, u64* idx1, int n) {
    for (int step = 1; step < n; step <<= 1) {
        const int pairs = n / (2 * step);
        for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
            const int lo = p * 2 * step;
            if constexpr (mask_is_hwfifo<RNG>::value)
                *hw = argmax_pair_hw<RNG>(*hw, val0, val1, idx0, idx1, lo, lo + step);
            else if (2 * pairs - 1 <= slots)
                argmax_pair<RNG>(tape + (pairs + p - 1) * ARGMAX_W, val0, val1, idx0, idx1, lo, lo + step);
            else
                argmax_pair_own<RNG>(mblk, seed, c, pairs + p - 1, val0, val1, idx0, idx1, lo, lo + step);
        }
        __syncthreads();
    }
}
// Draw the slots 0 to need - 1 into shared memory
template <class RNG>
__device__ __forceinline__ void argmax_fill(unsigned int* tape, const MaskBlock<RNG>& mblk, RNG* hw, u64 seed, u64 c, int slots, int need) {
    if constexpr (mask_is_hwfifo<RNG>::value) {
        __syncthreads();
        mask_init(hw, mblk, seed, c * (u64)blockDim.x + (u64)threadIdx.x, 0);
    } else {
        mask_cta_fill<RNG, ARGMAX_W, ARGMAX_MAX>(tape, mblk, seed, c, need < slots ? need : slots);
    }
}

// Winner of each chunk of a row
template <class RNG>
__global__ void argmax_level1_kernel(const int64_t* __restrict__ x,
                                     int64_t* __restrict__ pv,
                                     int64_t* __restrict__ pi,
                                     long long B, long long V, long long CHUNK,
                                     long long NC,
                                     unsigned long long seed_c,
                                     unsigned long long seed_m,
                                     const int64_t* __restrict__ device_seeds,
                                     long long seed_offset) {
    MaskBlock<RNG> mblk;
    (void)seed_m;
    if (device_seeds != nullptr) seed_c = (u64)device_seeds[seed_offset];
    extern __shared__ unsigned int argmax_smem[];
    u64* smem = (u64*)(argmax_smem + mask_smem<RNG>::words);
    u64* val0 = smem;
    u64* val1 = smem + CHUNK;
    u64* idx0 = smem + 2 * CHUNK;
    u64* idx1 = smem + 3 * CHUNK;
    const long long blk = blockIdx.x;
    const long long row = blk / NC;
    const long long chunk = blk - row * NC;
    const long long g0 = chunk * CHUNK;
    for (long long s = threadIdx.x; s < CHUNK; s += blockDim.x) {
        const long long g = g0 + s;
        if (g < V) {
            val0[s] = (u64)x[row * V + g];
            val1[s] = (u64)x[(B + row) * V + g];
            idx0[s] = (u64)g;
            idx1[s] = 0;
        } else {                         // public sentinel, loses every compare
            val0[s] = ARGMAX_SENT_VAL; val1[s] = 0;
            idx0[s] = (u64)V;          idx1[s] = 0;
        }
    }
    RNG hw;
    unsigned int* tape = (unsigned int*)(smem + 4 * CHUNK);
    const int slots = argmax_tape_slots<RNG>((int)CHUNK);
    argmax_fill<RNG>(tape, mblk, &hw, seed_c, (u64)blk, slots, (int)CHUNK - 1);
    argmax_fold<RNG>(mblk, tape, slots, &hw, seed_c, (u64)blk, val0, val1, idx0, idx1, (int)CHUNK);
    if (threadIdx.x == 0) {
        pv[row * NC + chunk] = (int64_t)val0[0];
        pv[(B + row) * NC + chunk] = (int64_t)val1[0];
        pi[row * NC + chunk] = (int64_t)idx0[0];
        pi[(B + row) * NC + chunk] = (int64_t)idx1[0];
    }
}

template <class RNG>
__device__ __forceinline__ u64 argmax_rand_modL(RNG* st, u64 L, u64 C) {
    u64 u = pg::tree_rnd(st, false);
    const u64 u2 = pg::tree_rnd(st, false);
    if (C != 0 && u >= (0ULL - C)) u = u2;
    return u % L;
}

template <class ST>
__device__ __forceinline__ void argmax_to_modL(ST* st, u64 s0, u64 s1, long long L, u64 D, u64* i0, u64* i1) {
    Share xa; xa.s0 = (~(s0 >> 63)) & 1ULL; xa.s1 = 0;
    Share yb; yb.s0 = 0; yb.s1 = (~(s1 >> 63)) & 1ULL;
    const Share t = pg::pini_and(st, xa, yb);
    const u64 wB0 = (1ULL ^ t.s0) & 1ULL;
    const u64 wB1 = t.s1 & 1ULL;
    // Conversion to arithmetic shares modulo L
    const u64 Lu = (u64)L;
    const u64 rb = (u64)curand(st) & 1ULL;
    const u64 rrb = (u64)curand(st) & 1ULL;
    const u64 rA1 = argmax_rand_modL(st, Lu, D);
    const auto red = [=](u64 v) { return v >= Lu ? v - Lu : v; };     // v < 2 L
    const u64 rA0 = red(rb + Lu - rA1);
    const u64 rB0 = pg::pini_xor_opaque(rb, rrb);
    const u64 m0 = pg::pini_xor_opaque(wB0, rB0);
    const u64 m1 = pg::pini_xor_opaque(wB1, rrb);
    const u64 z = m0 ^ m1;
    const u64 f0 = red(1ULL + Lu - rA0), f1 = red(Lu - rA1);     // no 64-bit division here: no branch on z
    const u64 w0 = z ? f0 : rA0;         // z + rA0 (1 - 2z)
    const u64 w1 = z ? f1 : rA1;         // rA1 (1 - 2z)
    const u64 rho = argmax_rand_modL(st, Lu, D);
    *i0 = ((s0 % Lu) + rho + (Lu - (w0 * D) % Lu)) % Lu;
    *i1 = ((s1 % Lu) + (Lu - rho) + (Lu - (w1 * D) % Lu)) % Lu;
}

// Winner of a row
template <class RNG>
__global__ void argmax_level2_kernel(const int64_t* __restrict__ pv,
                                     const int64_t* __restrict__ pi,
                                     int64_t* __restrict__ out,
                                     long long B, long long V, long long NC,
                                     long long NCp, long long L, u64 D,
                                     unsigned long long seed_c,
                                     unsigned long long seed_m,
                                     unsigned long long seed_e,
                                     const int64_t* __restrict__ device_seeds,
                                     long long seed_offset) {
    MaskBlock<RNG> mblk;
    (void)seed_m; (void)seed_e;
    if (device_seeds != nullptr) seed_c = (u64)device_seeds[seed_offset];
    extern __shared__ unsigned int argmax_smem[];
    u64* smem = (u64*)(argmax_smem + mask_smem<RNG>::words);
    u64* val0 = smem;
    u64* val1 = smem + NCp;
    u64* idx0 = smem + 2 * NCp;
    u64* idx1 = smem + 3 * NCp;
    const long long row = blockIdx.x;
    for (long long s = threadIdx.x; s < NCp; s += blockDim.x) {
        if (s < NC) {
            val0[s] = (u64)pv[row * NC + s];
            val1[s] = (u64)pv[(B + row) * NC + s];
            idx0[s] = (u64)pi[row * NC + s];
            idx1[s] = (u64)pi[(B + row) * NC + s];
        } else {
            val0[s] = ARGMAX_SENT_VAL; val1[s] = 0;
            idx0[s] = (u64)V;          idx1[s] = 0;
        }
    }
    RNG hw;
    unsigned int* tape = (unsigned int*)(smem + 4 * NCp);
    const int slots = argmax_tape_slots<RNG>((int)NCp);
    argmax_fill<RNG>(tape, mblk, &hw, seed_c, (u64)row, slots, (int)NCp - (L <= 0));     // slot NCp - 1: the epilogue
    argmax_fold<RNG>(mblk, tape, slots, &hw, seed_c, (u64)row, val0, val1, idx0, idx1, (int)NCp);
    if (threadIdx.x != 0) return;
    const u64 s0 = idx0[0], s1 = idx1[0];
    if (L <= 0) {
        out[row] = (int64_t)s0;
        out[B + row] = (int64_t)s1;
        return;
    }
    u64 i0, i1;
    if constexpr (mask_is_hwfifo<RNG>::value) {
        argmax_to_modL(&hw, s0, s1, L, D, &i0, &i1);
    } else {
        RegStream<ARGMAX_W> st;              // slot NCp - 1
        if (NCp > slots) {
            argmax_slot_draw<RNG>(&st, mblk, seed_c, (u64)row, (int)NCp - 1);
        } else {
            #pragma unroll
            for (int j = 0; j < ARGMAX_W; ++j) st.w[j] = tape[(NCp - 1) * ARGMAX_W + j];
            st.i = 0;
        }
        argmax_to_modL(&st, s0, s1, L, D, &i0, &i1);
    }
    out[row] = (int64_t)i0;
    out[B + row] = (int64_t)i1;
}

void argmax_level1_launch(const int64_t* x, int64_t* pv, int64_t* pi,
                          long long B, long long V, long long CHUNK, long long NC,
                          unsigned long long seed_c, unsigned long long seed_m,
                          const int64_t* device_seeds, long long seed_offset,
                          cudaStream_t stream) {
    const size_t base = (size_t)4 * CHUNK * sizeof(u64);
    #define ARGMAX_L1_LAUNCH(RNG)                                                \
        do {                                                                     \
            const size_t smem = base + (mask_smem<RNG>::words                    \
                    + argmax_tape_words<RNG, ARGMAX_W>(argmax_tape_slots<RNG>((int)CHUNK))) \
                    * sizeof(unsigned int);                                      \
            if (smem > 48 * 1024)                                                \
                cudaFuncSetAttribute(argmax_level1_kernel<RNG>,                  \
                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);     \
            argmax_level1_kernel<RNG><<<(unsigned)(B * NC), 256, smem, stream>>>( \
                x, pv, pi, B, V, CHUNK, NC, seed_c, seed_m,                      \
                device_seeds, seed_offset);                                      \
        } while (0)
    MASKEDML_MASK_DISPATCH(ARGMAX_L1_LAUNCH(RNGSEL));
    #undef ARGMAX_L1_LAUNCH
}

void argmax_level2_launch(const int64_t* pv, const int64_t* pi, int64_t* out,
                          long long B, long long V, long long NC, long long NCp,
                          long long L, unsigned long long D,
                          unsigned long long seed_c, unsigned long long seed_m,
                          unsigned long long seed_e,
                          const int64_t* device_seeds, long long seed_offset,
                          cudaStream_t stream) {
    const size_t base = (size_t)4 * NCp * sizeof(u64);
    #define ARGMAX_L2_LAUNCH(RNG)                                                \
        do {                                                                     \
            const size_t smem = base + (mask_smem<RNG>::words                    \
                    + argmax_tape_words<RNG, ARGMAX_W>(argmax_tape_slots<RNG>((int)NCp))) \
                    * sizeof(unsigned int);                                      \
            if (smem > 48 * 1024)                                                \
                cudaFuncSetAttribute(argmax_level2_kernel<RNG>,                  \
                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);     \
            argmax_level2_kernel<RNG><<<(unsigned)B, 256, smem, stream>>>(       \
                pv, pi, out, B, V, NC, NCp, L, D, seed_c, seed_m, seed_e,        \
                device_seeds, seed_offset);                                      \
        } while (0)
    MASKEDML_MASK_DISPATCH(ARGMAX_L2_LAUNCH(RNGSEL));
    #undef ARGMAX_L2_LAUNCH
}

__device__ __forceinline__ u64 warp_sum_u64(u64 v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

// One 64-bit comparison
__device__ __noinline__ Share argmax_ltz64_sw(const unsigned int* w, u64 d0, u64 d1) {
    RegStream<ARGMAX_CW> st;
    #pragma unroll
    for (int j = 0; j < ARGMAX_CW; ++j) st.w[j] = w[j];
    st.i = 0;
    return pg::ltz_st<64>(&st, d0, d1);
}
template <class RNG> struct ArgmaxHwShare { RNG st; Share m; };
template <class RNG>
__device__ __noinline__ ArgmaxHwShare<RNG> argmax_ltz64_hw(RNG st, u64 d0, u64 d1) {
    ArgmaxHwShare<RNG> r;
    r.m = pg::ltz_st<64>(&st, d0, d1);
    r.st = st;
    return r;
}
template <class RNG>
__device__ __forceinline__ Share argmax_ltz64(const unsigned int* w, RNG* hw, u64 d0, u64 d1) {
    if constexpr (mask_is_hwfifo<RNG>::value) {
        const ArgmaxHwShare<RNG> r = argmax_ltz64_hw<RNG>(*hw, d0, d1);
        *hw = r.st;
        return r.m;
    } else {
        return argmax_ltz64_sw(w, d0, d1);
    }
}

template <class RNG>
__global__ void argmax_head_kernel(const int64_t* __restrict__ x,
                                   const int64_t* __restrict__ y,
                                   int64_t* __restrict__ out,
                                   long long B, long long V, long long CH,
                                   long long L, u64 D, long long topk,
                                   int has_k,
                                   unsigned long long seed_tc,
                                   unsigned long long seed_tm,
                                   unsigned long long seed_hc,
                                   unsigned long long seed_hf,
                                   unsigned long long seed_e,
                                   const int64_t* __restrict__ device_seeds,
                                   long long seed_offset) {
    MaskBlock<RNG> mblk;
    (void)seed_tm; (void)seed_hf; (void)seed_e;
    if (device_seeds != nullptr) {
        seed_tc = (u64)device_seeds[seed_offset];
        seed_hc = (u64)device_seeds[seed_offset + 2];
    }
    extern __shared__ unsigned int argmax_smem[];
    u64* smem = (u64*)(argmax_smem + mask_smem<RNG>::words);
    u64* val0 = smem;
    u64* val1 = smem + CH;
    u64* idx0 = smem + 2 * CH;
    u64* idx1 = smem + 3 * CH;
    const long long row = blockIdx.x;
    const long long oc = 1 + (has_k ? 1 : 0);
    for (long long s = threadIdx.x; s < CH; s += blockDim.x) {
        if (s < V) {
            val0[s] = (u64)x[row * V + s];
            val1[s] = (u64)x[(B + row) * V + s];
            idx0[s] = (u64)s;
            idx1[s] = 0;
        } else {                         // public sentinel, loses every compare
            val0[s] = ARGMAX_SENT_VAL; val1[s] = 0;
            idx0[s] = (u64)V;          idx1[s] = 0;
        }
    }
    RNG hw;
    unsigned int* tape = (unsigned int*)(smem + 4 * CH);
    unsigned int* ctape = tape + argmax_tape_words<RNG, ARGMAX_W>((int)CH);       // V + 1 slots of 8 words, if has_k
    if constexpr (mask_is_hwfifo<RNG>::value) {
        __syncthreads();
        mask_init(&hw, mblk, seed_tc, (u64)row * (u64)blockDim.x + (u64)threadIdx.x, 0);
    } else {
        mask_cta_fill<RNG, ARGMAX_W, ARGMAX_HEAD_MAX>(tape, mblk, seed_tc, (u64)row, (int)CH - (L <= 0));
        if (has_k) mask_cta_fill<RNG, ARGMAX_CW, ARGMAX_HEAD_MAX + 1>(ctape, mblk, seed_hc, (u64)row, (int)V + 1);
    }
    u64 h0 = 0, h1 = 0;
    if (has_k) {
        long long yy = y[row];
        if (yy < 0) yy = 0;
        if (yy >= V) yy = V - 1;
        const u64 xy0 = val0[yy], xy1 = val1[yy];
        u64 c0 = 0, c1 = 0;
        for (long long kk = threadIdx.x; kk < V; kk += blockDim.x) {
            const u64 d0 = xy0 - val0[kk];   // share-local x_y - x_k
            const u64 d1 = xy1 - val1[kk];
            const Share m = argmax_ltz64<RNG>(ctape + kk * ARGMAX_CW, &hw, d0, d1);
            c0 += m.s0; c1 += m.s1;              // [x_k > x_y] (k = y: ltz(0) = 0)
        }
        c0 = warp_sum_u64(c0);
        c1 = warp_sum_u64(c1);
        if (threadIdx.x == 0) {
            c0 -= (u64)topk;                 // cnt - k on share 0
            const Share h = argmax_ltz64<RNG>(ctape + V * ARGMAX_CW, &hw, c0, c1);   // [cnt < k]
            h0 = h.s0; h1 = h.s1;
        }
        __syncthreads();
    }
    argmax_fold<RNG>(mblk, tape, (int)CH, &hw, 0, 0, val0, val1, idx0, idx1, (int)CH);
    if (threadIdx.x != 0) return;
    if (has_k) {
        out[row * oc + 1] = (int64_t)h0;
        out[(B + row) * oc + 1] = (int64_t)h1;
    }
    const u64 s0 = idx0[0], s1 = idx1[0];
    if (L <= 0) {
        out[row * oc] = (int64_t)s0;
        out[(B + row) * oc] = (int64_t)s1;
        return;
    }
    u64 i0, i1;                          // the epilogue of level 2
    if constexpr (mask_is_hwfifo<RNG>::value) argmax_to_modL(&hw, s0, s1, L, D, &i0, &i1);
    else {
        RegStream<ARGMAX_W> st;          // slot CH - 1
        #pragma unroll
        for (int j = 0; j < ARGMAX_W; ++j) st.w[j] = tape[(CH - 1) * ARGMAX_W + j];
        st.i = 0;
        argmax_to_modL(&st, s0, s1, L, D, &i0, &i1);
    }
    out[row * oc] = (int64_t)i0;
    out[(B + row) * oc] = (int64_t)i1;
}

void argmax_head_launch(const int64_t* x, const int64_t* y, int64_t* out,
                        long long B, long long V, long long CH, long long L,
                        unsigned long long D, long long topk, int has_k,
                        unsigned long long seed_tc, unsigned long long seed_tm,
                        unsigned long long seed_hc, unsigned long long seed_hf,
                        unsigned long long seed_e,
                        const int64_t* device_seeds, long long seed_offset,
                        cudaStream_t stream) {
    const size_t base = (size_t)4 * CH * sizeof(u64);
    MASKEDML_MASK_DISPATCH((
    argmax_head_kernel<RNGSEL><<<(unsigned)B, 32,
                              base + (mask_smem<RNGSEL>::words + argmax_tape_words<RNGSEL, ARGMAX_W>((int)CH)
                                      + (has_k ? argmax_tape_words<RNGSEL, ARGMAX_CW>((int)V + 1) : 0)) * sizeof(unsigned int),
                              stream>>>(
        x, y, out, B, V, CH, L, D, topk, has_k, seed_tc, seed_tm, seed_hc,
        seed_hf, seed_e, device_seeds, seed_offset)));
}

MASKEDML_AES_ROOT_DEFINE
