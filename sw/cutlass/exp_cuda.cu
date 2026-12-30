// Exponential function: repeated squaring
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdint>
#include <c10/util/Exception.h>
#include "pini_core.cuh"
#include "trunc_ts.cuh"
#include "aes_root.cuh"
#include "mask_stream.cuh"

using maskedml::pini::pini_mul1;
using maskedml::pini::u64;

// TS1: truncation with one random word
template <class RNG, bool TS1>
__global__ void exp_kernel(const int64_t* __restrict__ y,
                           const int64_t* __restrict__ mask,
                           int64_t* __restrict__ out,
                           long long N, long long F, int T, long long S,
                           unsigned long long seed,
                           const int64_t* __restrict__ device_seeds,
                           long long seed_offset) {
    MaskBlock<RNG> mblk;
    if (device_seeds != nullptr) seed = (u64)device_seeds[seed_offset];
    long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    long long total = N * F;
    if (e >= total) return;
    long long i = e / F, f = e % F;
    long long idx0 = i * F + f, idx1 = (i + N) * F + f;

    u64 y0 = (u64)y[idx0], y1 = (u64)y[idx1];
    u64 m0 = (u64)mask[idx0], m1 = (u64)mask[idx1];

    const int lgS = __ffsll((unsigned long long)S) - 1;
    RNG st;
    mask_init(&st, mblk, seed, (unsigned long long)e, 0);

    u64 o0, o1;
    pini_mul1(&st, y0, y1, m0, m1, &o0, &o1);
    y0 = o0; y1 = o1;

    // T times: y = truncate(y * y)
    for (int t = 0; t < T; ++t) {
        pini_mul1(&st, y0, y1, y0, y1, &o0, &o1);
        ts::ts1_nonneg_st(&st, o0, o1, lgS, &y0, &y1);
    }

    out[idx0] = (int64_t)y0;
    out[idx1] = (int64_t)y1;
}

void exp_cuda_launch(const int64_t* y, const int64_t* mask, int64_t* out,
                     long long N, long long F, int T, long long S,
                     unsigned long long seed,
                     const int64_t* device_seeds, long long seed_offset,
                     cudaStream_t stream) {
    TORCH_CHECK(S >= 2 && S <= (1LL << ts::TS1_MAX_K) && (S & (S - 1)) == 0,
                "exp_fused: the TS rescale of the squaring chain needs a power-of-two scale S (got ", S, ")");
    long long total = N * F;
    int threads = 256;
    long long blocks = (total + threads - 1) / threads;
    MASKEDML_MASK_DISPATCH((
        exp_kernel<RNGSEL, true><<<(unsigned int)blocks, threads,
                          mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
            y, mask, out, N, F, T, S, seed, device_seeds, seed_offset)));
}

MASKEDML_AES_ROOT_DEFINE
