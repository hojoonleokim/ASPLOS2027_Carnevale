// Gives each thread the random words of its elements
#pragma once
#include "mask_stream.cuh"

#define MASK_WALK_SHARED_THREADS 128
template <class RNG, bool SH> struct walk_shared {
    static const bool value = SH && mask_block_words<RNG>::value == 16 && !mask_is_hwfifo<RNG>::value;
};
template <class RNG, int W, bool SH = false> struct walk_group {
    static_assert(W >= 1 && W <= 16, "a block serves at least one element");
    static const int value = walk_shared<RNG, SH>::value ? 1
                           : mask_block_words<RNG>::value == 16 ? 16 / W : W % 4 == 0 ? 1 : W % 2 == 0 ? 2 : 4;
};

template <class RNG, int G, int W, class F>
__device__ __forceinline__ void mask_walk_own(const MaskBlock<RNG>& mblk, unsigned long long seed,
                                              unsigned long long blk, long long total, const F& f,
                                              unsigned long long index0 = 0) {
    const long long T = (long long)blockDim.x;
    const long long e0 = (long long)blk * (G * T) + (long long)threadIdx.x;
    if (e0 >= total) return;
    RNG st;
    mask_init(&st, mblk, seed, index0 + (unsigned long long)e0, 0);
    if constexpr (mask_is_hwfifo<RNG>::value) {
#pragma unroll
        for (int j = 0; j < G; ++j) {
            const long long e = e0 + (long long)j * T;
            if (e < total) f(&st, e, f.load(e));
        }
    } else {
        RegStream<G * W> ws;
#pragma unroll
        for (int i = 0; i < G * W; ++i) ws.w[i] = curand(&st);
        typename F::In in[G];
        if (e0 + (G - 1) * T < total) {          // the usual case, without a test per element
            constexpr int A = W == 3 && mask_smem<RNG>::words == 0 && mask_block_words<RNG>::value == 4 ? 2 : G;
#pragma unroll
            for (int j = 0; j < A; ++j) in[j] = f.load(e0 + (long long)j * T);
#pragma unroll
            for (int j = 0; j < G; ++j) {
                if (j > 0 && j + A - 1 < G) in[j + A - 1] = f.load(e0 + (long long)(j + A - 1) * T);
                ws.i = j * W;
                f(&ws, e0 + (long long)j * T, in[j]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < G; ++j) {
                const long long e = e0 + (long long)j * T;
                if (e >= total) break;
                ws.i = j * W;
                f(&ws, e, f.load(e));
            }
        }
    }
}

template <class RNG, int W, class F>
__device__ __forceinline__ void mask_walk_shared(const MaskBlock<RNG>& mblk, unsigned long long seed,
                                                 unsigned long long blk, long long total, const F& f,
                                                 unsigned long long index0 = 0) {
    constexpr int T = MASK_WALK_SHARED_THREADS, BW = mask_block_words<RNG>::value, NB = T * W / BW;
    static_assert(BW == 16, "8 W blocks of 16 words");
    __shared__ __align__(16) unsigned int s_w[NB * BW];
    const int tid = (int)threadIdx.x;
    const long long e0 = (long long)blk * T, e = e0 + tid;
    const int n = total - e0 < T ? (int)(total - e0) : T;       // elements of this block
    typename F::In in;
    if (tid < n) in = f.load(e);                                // on its way while the words are drawn
    const int nb = (n * W + BW - 1) / BW;                       // blocks they need
    for (int b = tid; b < nb; b += (int)blockDim.x) {
        RNG st;
        mask_init(&st, mblk, seed, index0 + blk * (unsigned long long)NB + (unsigned long long)b, 0);
#pragma unroll
        for (int i = 0; i < BW; i += 4) {
            uint4 q;
            q.x = curand(&st); q.y = curand(&st); q.z = curand(&st); q.w = curand(&st);
            *(uint4*)(s_w + b * BW + i) = q;
        }
    }
    __syncthreads();
    if (tid >= n) return;
    RegStream<W> ws;
#pragma unroll
    for (int i = 0; i < W; ++i) ws.w[i] = s_w[tid * W + i];
    ws.i = 0;
    f(&ws, e, in);
}

template <class RNG, int G, int W, bool SH = false, class F>
__device__ __forceinline__ void mask_walk(const MaskBlock<RNG>& mblk, unsigned long long seed,
                                          unsigned long long blk, long long total, const F& f,
                                          unsigned long long index0 = 0) {
    if constexpr (walk_shared<RNG, SH>::value) {
        static_assert(G == 1, "one element per thread");
        mask_walk_shared<RNG, W>(mblk, seed, blk, total, f, index0);
    } else {
        mask_walk_own<RNG, G, W>(mblk, seed, blk, total, f, index0);
    }
}

struct WalkGrid { unsigned int blocks; int threads; };
template <class RNG, bool SH = false> static inline WalkGrid walk_grid(long long total, long long G) {
    const int threads = mask_is_hwfifo<RNG>::value ? 256
                      : walk_shared<RNG, SH>::value ? MASK_WALK_SHARED_THREADS
                      : (mask_smem<RNG>::words == 0 || total < 65536LL) ? 64 : 256;
    return {(unsigned int)((total + G * threads - 1) / (G * threads)), threads};
}
