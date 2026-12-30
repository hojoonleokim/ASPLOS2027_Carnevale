// Limb split and masks for the product of two masked matrices
#ifndef BMM_TC_KERNELS_CUH
#define BMM_TC_KERNELS_CUH

#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <cstdint>

#include "trunc_ts.cuh"
#include "mask_stream.cuh"

typedef unsigned long long u64;
typedef int64_t i64;

template <class RNG>
static __device__ __forceinline__ u64 pb_philox64(const MaskBlock<RNG>& mblk,
                                                  u64 seed, u64 e) {
  RNG st;
  mask_init(&st, mblk, seed, e, 0);
  u64 lo = curand(&st);
  u64 hi = curand(&st);
  return (hi << 32) | lo;
}

// Split into centered bytes
static __device__ __forceinline__ void pb_split_centered(u64 v, int8_t *s) {
#pragma unroll
  for (int i = 0; i < 8; ++i)
    s[i] = (int8_t)((int)((v >> (8 * i)) & 255ull) - 128);
}

// Split into balanced signed bytes
static __device__ __forceinline__ void pb_split_signed(u64 v, int8_t *s) {
  i64 rr = (i64)v;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    int d = (int)(((rr & 255) + 128) & 255) - 128;
    s[j] = (int8_t)d;
    rr = (rr - d) >> 8;
  }
}

// Split the left operand
static __global__ void pb_prep_a_hpc_kernel(const i64 *x0, const i64 *x1,
                                            int8_t *aL0, int8_t *aL1,
                                            long long total, int M, int K) {
  const long long stride = (long long)gridDim.x * blockDim.x;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const long long e = idx / ((long long)M * K);
    const long long rem = idx - e * (long long)M * K;
    const int m = (int)(rem / K), k = (int)(rem - (long long)m * K);
    int8_t s0[8], s1[8];
    pb_split_centered((u64)x0[idx], s0);
    pb_split_centered((u64)x1[idx], s1);
    int8_t *r0 = aL0 + (e * M + m) * (long long)(8 * K);
    int8_t *r1 = aL1 + (e * M + m) * (long long)(8 * K);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      r0[(long long)i * K + k] = s0[i];
      r1[(long long)i * K + k] = s1[i];
    }
  }
}

template <class RNG = maskedml_aes::AesStream>
static __global__ void pb_prep_b_hpc_kernel(const i64 *y0, const i64 *y1,
                                            int8_t *bL0, int8_t *bL1,
                                            i64 *cc0, i64 *cc1, u64 seed_,
                                            long long rows, int K,
                                            int kblocks,
                                            const int64_t *__restrict__ seedp,
                                            int seed_idx) {
  MaskBlock<RNG> mblk;
  const u64 seed = seedp ? (u64)seedp[seed_idx] : seed_;
  const long long row = (long long)blockIdx.x / kblocks;
  const int kb = (int)((long long)blockIdx.x - row * kblocks);
  if (row >= rows) return;
  int8_t *r0 = bL0 + row * (long long)(8 * K);
  int8_t *r1 = bL1 + row * (long long)(8 * K);
  u64 part0 = 0, part1 = 0;
  for (int k = kb * (int)blockDim.x + (int)threadIdx.x; k < K;
       k += kblocks * (int)blockDim.x) {
    const long long idx = row * (long long)K + k;
    const u64 r = pb_philox64<RNG>(mblk, seed, (u64)idx);
    const u64 yp0 = (u64)y0[idx] + r;
    const u64 yp1 = (u64)y1[idx] - r;
    part0 += yp0;
    part1 += yp1;
    int8_t s0[8], s1[8];
    pb_split_signed(yp0, s0);
    pb_split_signed(yp1, s1);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      r0[(long long)(7 - j) * K + k] = s0[j];
      r1[(long long)(7 - j) * K + k] = s1[j];
    }
  }
  __shared__ u64 red[256], red2[256];
  const int t = (int)threadIdx.x;
  red[t] = part0;
  red2[t] = part1;
  __syncthreads();
  for (int s = (int)blockDim.x >> 1; s > 0; s >>= 1) {
    if (t < s) { red[t] += red[t + s]; red2[t] += red2[t + s]; }
    __syncthreads();
  }
  if (t == 0) {
    atomicAdd((unsigned long long *)(cc0 + row),
              red[0] * 0x8080808080808080ull);
    atomicAdd((unsigned long long *)(cc1 + row),
              red2[0] * 0x8080808080808080ull);
  }
}

template <class RNG = maskedml_aes::AesStream>
static __global__ void pb_hpc_fin_kernel(const i64 *zacc, i64 *z0, i64 *z1,
                                         long long total, int ts_k,
                                         unsigned long long seed_,
                                         const i64 *__restrict__ seedp,
                                         int seed_idx) {
  MaskBlock<RNG> mblk;
  const u64 seed = seedp ? (u64)seedp[seed_idx] : seed_;
  const long long stride = (long long)gridDim.x * blockDim.x;
  for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    if (ts_k == 0) {
      z1[idx] = zacc[idx];
      continue;
    }
    long long q0, q1;
    ts::ts_biased_pair<RNG>(mblk, seed, (u64)idx, (u64)z0[idx],
                            (u64)zacc[idx], ts_k, &q0, &q1);
    z0[idx] = q0;
    z1[idx] = q1;
  }
}

static inline int pb_blocks(long long total, int threads) {
  long long b = (total + threads - 1) / threads;
  if (b > 262144) b = 262144;
  if (b < 1) b = 1;
  return (int)b;
}

static __global__ void pb_transpose64_kernel(const i64 *in, i64 *out, int K,
                                             int N) {
  __shared__ i64 tile[32][33];
  const long long b = blockIdx.z;
  const i64 *ib = in + b * (long long)K * N;
  i64 *ob = out + b * (long long)N * K;
  const int in_n = blockIdx.x * 32 + threadIdx.x;   // column of in  (N)
  const int in_k = blockIdx.y * 32 + threadIdx.y;   // row    of in  (K)
  if (in_n < N && in_k < K)
    tile[threadIdx.y][threadIdx.x] = ib[(long long)in_k * N + in_n];
  __syncthreads();
  const int out_k = blockIdx.y * 32 + threadIdx.x;  // column of out (K)
  const int out_n = blockIdx.x * 32 + threadIdx.y;  // row    of out (N)
  if (out_k < K && out_n < N)
    ob[(long long)out_n * K + out_k] = tile[threadIdx.x][threadIdx.y];
}

#endif
