// Comparison with zero
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdint>
#include "pini_binary.cuh"
#include "pini_ltz.cuh"
#include "aes_root.cuh"
#include "mask_stream.cuh"

using namespace maskedml::pini;
template <class RNG = maskedml_aes::AesStream>
__global__ void ltz_kernel_tree(const int64_t* __restrict__ x,
                                int64_t* __restrict__ out,
                                long long N, long long F, int nbits,
                                unsigned long long seed,
                                const int64_t* __restrict__ device_seeds,
                                long long seed_offset) {
    MaskBlock<RNG> mblk;
    if (device_seeds != nullptr)
        seed = (u64)device_seeds[seed_offset];
    long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    long long total = N * F;
    if (e >= total) return;
    long long i = e / F, f = e % F;
    u64 x0 = (u64)x[i * F + f];
    u64 x1 = (u64)x[(i + N) * F + f];

    RNG st;
    mask_init(&st, mblk, seed, (unsigned long long)e, 0);

    int log_bits = (nbits == 64) ? 6 : (nbits == 32) ? 5 : (nbits == 16) ? 4 : 3;
    u64 ps0, ps1;
    Share G = msb_tree<false>(
        &st, x0, x1, TREE_PLAIN[log_bits - 3], &ps0, &ps1);

    int spos = nbits - 1;
    u64 s0 = (G.s0 ^ (ps0 >> spos)) & 1ULL;
    u64 s1 = (G.s1 ^ (ps1 >> spos)) & 1ULL;

    u64 rbits = (u64)curand(&st);
    u64 rrbbits = (u64)curand(&st);
    u64 rr = ((u64)curand(&st) << 32) | curand(&st);
    Share o = b2a_lane(rbits & 1ULL, rrbbits & 1ULL, rr, s0, s1);
    out[i * F + f] = (int64_t)o.s0;
    out[(i + N) * F + f] = (int64_t)o.s1;
}

template <class RNG = maskedml_aes::AesStream>
__global__ void ltz_kernel_packed_tree(const int64_t* __restrict__ x,
                                       int64_t* __restrict__ out,
                                       long long N, long long F, long long Fp,
                                       int nbits, int lanes,
                                       unsigned long long seed,
                                       const int64_t* __restrict__ device_seeds,
                                       long long seed_offset) {
    MaskBlock<RNG> mblk;
    if (device_seeds != nullptr)
        seed = (u64)device_seeds[seed_offset];
    long long w = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    long long words_per_row = Fp / lanes;
    long long total_words = N * words_per_row;
    if (w >= total_words) return;
    long long i = w / words_per_row;
    long long wcol = w % words_per_row;
    long long base = wcol * lanes;

    const u64 lane_mask = (nbits == 64) ? ~0ULL : (((u64)1 << nbits) - 1);

    u64 p0 = 0, p1 = 0;
    for (int L = 0; L < lanes; ++L) {
        long long f = base + L;
        u64 v0 = 0, v1 = 0;
        if (f < F) {
            v0 = (u64)x[i * F + f] & lane_mask;
            v1 = (u64)x[(i + N) * F + f] & lane_mask;
        }
        p0 |= v0 << (nbits * L);
        p1 |= v1 << (nbits * L);
    }

    RNG st;
    mask_init(&st, mblk, seed, (unsigned long long)w, 0);

    int log_bits = (nbits == 64) ? 6 : (nbits == 32) ? 5 : (nbits == 16) ? 4 : 3;
    u64 ps0, ps1;
    Share G = msb_tree<true>(
        &st, p0, p1, TREE_PACK[log_bits - 3], &ps0, &ps1);

    u64 rbits = (u64)curand(&st);
    u64 rrbbits = (u64)curand(&st);
    int half = nbits >> 1;
    for (int L = 0; L < lanes; ++L) {
        long long f = base + L;
        u64 rr = ((u64)curand(&st) << 32) | curand(&st);
        u64 s0 = ((G.s0 >> (L * half)) ^ (ps0 >> (nbits * L + nbits - 1))) & 1ULL;
        u64 s1 = ((G.s1 >> (L * half)) ^ (ps1 >> (nbits * L + nbits - 1))) & 1ULL;
        Share o = b2a_lane((rbits >> L) & 1ULL, (rrbbits >> L) & 1ULL, rr, s0, s1);
        if (f < F) {
            out[i * F + f] = (int64_t)o.s0;
            out[(i + N) * F + f] = (int64_t)o.s1;
        }
    }
}

template <int LANES, bool CL, class RNG>
__global__ void ltz_kernel_short(const int64_t* __restrict__ x,
                                 int64_t* __restrict__ out,
                                 long long N, long long F, long long C,
                                 unsigned long long seed,
                                 const int64_t* __restrict__ device_seeds,
                                 long long seed_offset) {
    constexpr int NBITS = 64 / LANES;
    MaskBlock<RNG> mblk;
    if (device_seeds != nullptr) seed = (u64)device_seeds[seed_offset];
    const long long u = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const long long words_per_row = (F + LANES - 1) / LANES;
    if (u >= N * words_per_row) return;
    long long index = u;                       // the stream index
    long long e0, step;
    int n = LANES;                             // lanes in use
    e0 = u * LANES;
    step = 1;
    if (LANES > 1 && words_per_row * LANES != F) {      // rows end with a short word
        const long long i = u / words_per_row;
        const long long left = F - (u - i * words_per_row) * LANES;
        e0 -= i * (words_per_row * LANES - F);
        if (left < LANES) n = (int)left;
    }
    const long long total = N * F;
    u64 v0[LANES], v1[LANES], m0[LANES], m1[LANES];
    #pragma unroll
    for (int L = 0; L < LANES; ++L) {
        v0[L] = v1[L] = 0;
        if (L < n) {
            v0[L] = (u64)x[e0 + L * step];
            v1[L] = (u64)x[e0 + L * step + total];
        }
    }
    RNG st;
    mask_init(&st, mblk, seed, (u64)index, 0);
    if constexpr (LANES == 1) {
        const Share o = ltz_st<64>(&st, v0[0], v1[0]);
        m0[0] = o.s0;
        m1[0] = o.s1;
    } else {
        ltz_lanes_st<LANES, NBITS>(&st, v0, v1, m0, m1);
    }
    #pragma unroll
    for (int L = 0; L < LANES; ++L)
        if (L < n) out[e0 + L * step] = (int64_t)m0[L];
    #pragma unroll
    for (int L = 0; L < LANES; ++L)
        if (L < n) out[e0 + L * step + total] = (int64_t)m1[L];
}

#define MML_LTZ_LAUNCH(KERNEL, BLOCKS, THREADS, ...)                           \
    MASKEDML_MASK_DISPATCH((                                                   \
        KERNEL<RNGSEL><<<(unsigned int)(BLOCKS), (THREADS),                    \
            mask_smem<RNGSEL>::words * sizeof(unsigned int),                   \
            stream>>>(__VA_ARGS__)))

#ifdef MASKEDML_ENABLE_HW_LOWERING
void ltz_cuda_launch(const int64_t* x, int64_t* out, long long N, long long F, int nbits, bool packed,
                     unsigned long long seed, const int64_t* device_seeds, long long seed_offset, cudaStream_t stream) {
    const int lanes = packed ? 64 / nbits : 1;
    const long long Fp = ((F + lanes - 1) / lanes) * lanes;
    const int threads = 256;
    const long long blocks = (N * (Fp / lanes) + threads - 1) / threads;
    if (packed)
        MML_LTZ_LAUNCH(ltz_kernel_packed_tree, blocks, threads,
                       x, out, N, F, Fp, nbits, lanes, seed, device_seeds, seed_offset);
    else
        MML_LTZ_LAUNCH(ltz_kernel_tree, blocks, threads,
                       x, out, N, F, nbits, seed, device_seeds, seed_offset);
}
#else
void ltz_cuda_launch(const int64_t* x, int64_t* out, long long N, long long F, int nbits, bool /*packed*/,
                     unsigned long long seed, const int64_t* device_seeds, long long seed_offset, cudaStream_t stream) {
    constexpr bool CL = false;
    const long long C = 1;
    const int lanes = 64 / nbits;
    const long long total_words = N * ((F + lanes - 1) / lanes);
    const int threads = 256;
    const unsigned int blocks = (unsigned int)((total_words + threads - 1) / threads);
#define MML_LTZ_SHORT(LANES_)                                                  \
    MASKEDML_MASK_DISPATCH(({                                                  \
        ltz_kernel_short<LANES_, CL, RNGSEL><<<blocks, threads,                \
            mask_smem<RNGSEL>::words * sizeof(unsigned int),                   \
            stream>>>(x, out, N, F, C, seed, device_seeds, seed_offset); }))
    if (lanes == 1) MML_LTZ_SHORT(1);
    else MML_LTZ_SHORT(2);
#undef MML_LTZ_SHORT
}
#endif

MASKEDML_AES_ROOT_DEFINE
