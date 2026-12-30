// Product of two masked matrices on Tensor Cores
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

#include "gemm_int.h"
#include "bmm_tc_kernels.cuh"
#include "aes_root.cuh"

#ifndef MASKEDML_MASKED_BMM
#error "bmm_tc_pipeline requires -DMASKEDML_MASKED_BMM"
#endif

void bmm_tc_qk_hpc_raw_pipeline(
    const int64_t* x, const int64_t* y, int64_t* dcc, int8_t* dAL,
    int8_t* dBL, int64_t* zacc, int64_t* z, long long h, long long G,
    long long Gk, long long M, long long K, long long N, int yrepsh,
    unsigned long long seed_b, unsigned long long seed_s,
    const int64_t* seedp, int seed_idx, int ts_k,
    unsigned long long seed_t) {
  const long long entries = h * G;
  const long long groups = h * Gk;
  const long long nx = entries * M * K;
  const long long ny = groups * N * K;
  const long long nz = entries * M * N;
  const long long rowsB = groups * N;
  const int threads = 256;
  const int kblocks = (int)((K + threads - 1) / threads);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

  int8_t* aL0 = dAL;
  int8_t* aL1 = dAL + entries * M * (long long)(8 * K);
  int8_t* bL0 = dBL;
  int8_t* bL1 = dBL + rowsB * (long long)(8 * K);
  int64_t* cc0 = dcc;
  int64_t* cc1 = dcc + rowsB;

  cudaMemsetAsync(dcc, 0, (size_t)(2 * rowsB) * sizeof(int64_t), stream);
  pb_prep_a_hpc_kernel<<<pb_blocks(nx, threads), threads,
      mask_smem<maskedml_aes::AesStream>::words * sizeof(unsigned int), stream>>>(
      x, x + nx, aL0, aL1, nx, (int)M, (int)K);
  MASKEDML_MASK_DISPATCH(MASKEDML_MASK_LAUNCH(
      pb_prep_b_hpc_kernel, RNGSEL, (unsigned)(rowsB * kblocks), threads,
      stream, y, y + ny, bL0, bL1, cc0, cc1, seed_b, rowsB, (int)K, kblocks,
      seedp, seed_idx));

  const long long bsA = M * 8 * K;
  const long long bsB = N * 8 * K;
  cutlass_gemm_s8limb_exact_batched(
      aL0, bL1, cc1, zacc, (int)M, (int)K, (int)N, (int)h, (int)G, yrepsh,
      bsA, bsB, N, nullptr, zacc, seed_s, 0, seedp, seed_idx + 1);
  cutlass_gemm_s8limb_exact_batched(
      aL1, bL0, cc0, zacc, (int)M, (int)K, (int)N, (int)h, (int)G, yrepsh,
      bsA, bsB, N, zacc);
  cutlass_gemm_s8limb_exact_batched(
      aL1, bL1, cc1, zacc, (int)M, (int)K, (int)N, (int)h, (int)G, yrepsh,
      bsA, bsB, N, zacc);
  cutlass_gemm_s8limb_exact_batched(
      aL0, bL0, cc0, z, (int)M, (int)K, (int)N, (int)h, (int)G, yrepsh,
      bsA, bsB, N, nullptr, z, seed_s, 1, seedp, seed_idx + 1);
  MASKEDML_MASK_DISPATCH(MASKEDML_MASK_LAUNCH(
      pb_hpc_fin_kernel, RNGSEL, pb_blocks(nz, threads), threads, stream,
      zacc, z, z + nz, nz, ts_k, seed_t, seedp, seed_idx + 2));
}

void bmm_tc_pv_hpc_raw_pipeline(
    const int64_t* x, const int64_t* v, int64_t* dV, int64_t* dcc,
    int8_t* dAL, int8_t* dBL, int64_t* zacc, int64_t* z, long long h,
    long long G, long long Gk, long long M, long long K, long long N,
    int yrepsh, unsigned long long seed_b, unsigned long long seed_s,
    const int64_t* seedp, int seed_idx, int ts_k,
    unsigned long long seed_t) {
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  dim3 grid((unsigned)((N + 31) / 32), (unsigned)((K + 31) / 32),
            (unsigned)(2 * h * Gk));
  dim3 block(32, 32, 1);
  pb_transpose64_kernel<<<grid, block, 0, stream>>>(v, dV, (int)K, (int)N);
  bmm_tc_qk_hpc_raw_pipeline(
      x, dV, dcc, dAL, dBL, zacc, z, h, G, Gk, M, K, N, yrepsh,
      seed_b, seed_s, seedp, seed_idx, ts_k, seed_t);
}

void maskedml_aes_set_root_tc_pipeline(const unsigned int* rk) {
    MASKEDML_AES_ROOT_INSTALL(rk);
}
