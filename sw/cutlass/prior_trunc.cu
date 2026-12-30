// Prior truncation kernels for Table 2 (two shares, ChaCha20)
//   - goubin_trunc:     Brosch et al. (A2B -> shift -> Bool refresh -> B2A) with Goubin 2001 A2B (U=21, B=256, E=8)
//   - coron_trunc:      Brosch et al. (A2B -> shift -> Bool refresh -> B2A) with Coron et al. 2015 Alg. 5 A2B (B=256, E=8)
//   - athanasiou_trunc: Athanasiou et al. Algorithm 3 share-local shift + refresh (512 elems/block, shared-mem ChaCha20)
#include <cuda_runtime.h>
#include <cstdint>

#include "aes_root.cuh"
#include "chacha_ctr.cuh"
#include "mask_stream.cuh"
#include "prior_trunc.cuh"

namespace prior_trunc {

enum { ALG_GOUBIN, ALG_CORON, ALG_ATH };

template <int W>
struct ArrStream {
    u32 w[W];
    int idx;
};

template <int W>
__device__ __forceinline__ u32 curand(ArrStream<W>* s) {
    return s->w[s->idx++];
}

__device__ __forceinline__ void chacha_gen16(u64 seed, u64 index, u32* out16) {
    const u32 zero = (seed & MML_MASK_ZERO_BIT) ? 1u : 0u;
    u32 in[16];
    maskedml_chacha::chacha_state(maskedml_aes::AES_ROOT_RK, seed & ~MML_MASK_ZERO_BIT, index, 0u, in);
    maskedml_chacha::chacha_block(in, out16);
    if (zero) {
#pragma unroll
        for (int i = 0; i < 16; ++i) out16[i] = 0u;
    }
}

// 32-bit mask words per element
template <int ALG>
struct Words {
    static constexpr int v = ALG == ALG_ATH ? 2 : ALG == ALG_CORON ? 10 : 6;
};

template <int ALG, int U, int W>
__device__ __forceinline__ void trunc_elem(const u32* w, u64 x0, u64 x1, int k, u64* q0, u64* q1) {
    ArrStream<W> st;
#pragma unroll
    for (int i = 0; i < W; ++i) st.w[i] = w[i];
    st.idx = 0;
    if constexpr (ALG == ALG_ATH) {
        const u64 r = draw_u64(&st);
        const u64 y0 = x0 >> k;
        const u64 y1 = 0ULL - ((0ULL - x1) >> k);
        *q0 = op_add(y0, r);
        *q1 = op_sub(y1, r);
    } else {
        exact_trunc_dev<ALG == ALG_CORON, U>(&st, x0, x1, k, q0, q1);
    }
}

template <int ALG, int U, int B, int E, int J>
__device__ __forceinline__ void step(const int64_t* __restrict__ x, int64_t* __restrict__ out,
                                     long long half, int k, u64 seed, u64 blk_base,
                                     long long e0, u32* blk) {
    constexpr int W = Words<ALG>::v;
    static_assert(W * E % 16 == 0, "elements per thread must consume whole ChaCha20 blocks");
    if constexpr (J < E) {
        constexpr int b = J * W / 16, off = J * W % 16;
        constexpr int head = (off + W <= 16) ? W : 16 - off;
        const long long e = e0 + (long long)B * J;
        if (e >= half) return;
        u32 w[W];
        if constexpr (off == 0) chacha_gen16(seed, blk_base + (u64)b, blk);
#pragma unroll
        for (int i = 0; i < head; ++i) w[i] = blk[off + i];
        if constexpr (head < W) {
            chacha_gen16(seed, blk_base + (u64)(b + 1), blk);
#pragma unroll
            for (int i = head; i < W; ++i) w[i] = blk[i - head];
        }
        u64 q0, q1;
        trunc_elem<ALG, U, W>(w, (u64)x[e], (u64)x[half + e], k, &q0, &q1);
        out[e] = (int64_t)q0;
        out[half + e] = (int64_t)q1;
        step<ALG, U, B, E, J + 1>(x, out, half, k, seed, blk_base, e0, blk);
    }
}

template <int ALG, int U, int B, int E>
__global__ void trunc_reg_kernel(const int64_t* __restrict__ x, int64_t* __restrict__ out,
                                 long long half, int k, u64 seed) {
    constexpr int NB = Words<ALG>::v * E / 16;
    u32 blk[16];
    const u64 blk_base = ((u64)blockIdx.x * (u64)B + (u64)threadIdx.x) * (u64)NB;
    const long long e0 = (long long)blockIdx.x * (long long)(B * E) + (long long)threadIdx.x;
    step<ALG, U, B, E, 0>(x, out, half, k, seed, blk_base, e0, blk);
}

// 512 elements per block, ChaCha20 masks staged in shared memory.
__global__ void trunc_ath_smem_kernel(const int64_t* __restrict__ x, int64_t* __restrict__ out,
                                      long long half, int k, u64 seed) {
    constexpr int CTA = 512, W = 2, BL = CTA * W / 16;
    __shared__ u32 s[CTA * W];
    const int tid = (int)threadIdx.x;
    const long long base = (long long)blockIdx.x * (long long)CTA;
    const long long rem = half - base;
    const int n = rem < (long long)CTA ? (int)rem : CTA;
    if (tid < (n * W + 15) / 16) {
        u32 blk[16];
        chacha_gen16(seed, (u64)blockIdx.x * (u64)BL + (u64)tid, blk);
#pragma unroll
        for (int i = 0; i < 16; ++i) s[tid * 16 + i] = blk[i];
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int loc = j * 256 + tid;
        if (loc < n) {
            const long long e = base + (long long)loc;
            u64 q0, q1;
            trunc_elem<ALG_ATH, 63, W>(&s[loc * W], (u64)x[e], (u64)x[half + e], k, &q0, &q1);
            out[e] = (int64_t)q0;
            out[half + e] = (int64_t)q1;
        }
    }
}

}  // namespace prior_trunc

void launch_goubin_trunc(const int64_t* x, int64_t* out, long long half, int k,
                         unsigned long long seed, cudaStream_t stream) {
    constexpr int B = 256, E = 8;
    const unsigned int blocks = (unsigned int)((half + B * E - 1LL) / (B * E));
    prior_trunc::trunc_reg_kernel<prior_trunc::ALG_GOUBIN, 21, B, E>
        <<<blocks, B, 0, stream>>>(x, out, half, k, seed);
}

void launch_coron_trunc(const int64_t* x, int64_t* out, long long half, int k,
                        unsigned long long seed, cudaStream_t stream) {
    constexpr int B = 256, E = 8;
    const unsigned int blocks = (unsigned int)((half + B * E - 1LL) / (B * E));
    prior_trunc::trunc_reg_kernel<prior_trunc::ALG_CORON, 63, B, E>
        <<<blocks, B, 0, stream>>>(x, out, half, k, seed);
}

void launch_athanasiou_trunc(const int64_t* x, int64_t* out, long long half, int k,
                             unsigned long long seed, cudaStream_t stream) {
    const unsigned int blocks = (unsigned int)((half + 511LL) / 512LL);
    prior_trunc::trunc_ath_smem_kernel<<<blocks, 256, 0, stream>>>(x, out, half, k, seed);
}

MASKEDML_AES_ROOT_DEFINE
