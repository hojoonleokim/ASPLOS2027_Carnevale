// Last step of a GEMM, simulated as a kernel of its own (k_fin_ts in tables/data/sim_cycles.csv): adds the parts of a split K and truncates.
// A build with marks (README.md) launches k_fin_ts_hwfifo, any other build k_fin_ts_philox, for the three shapes of the paper.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "aes_root.cuh"
#include "mask_stream.cuh"
#include "trunc_ts.cuh"

using u64 = unsigned long long;

// Shares 0 and 1 (a, b) of two neighboring outputs
struct Pair { u64 a0, a1, b0, b1; };

__device__ __forceinline__ Pair add_parts(const int64_t* partial, long long e0, long long half_off, size_t part_size, int parts) {
  Pair p{0, 0, 0, 0};
  for (int s = 0; s < parts; ++s) {
    const int64_t* p0 = partial + static_cast<size_t>(s) * part_size + e0;
    const int64_t* p1 = p0 + half_off;
    ulonglong2 u0 = *reinterpret_cast<const ulonglong2*>(p0);
    ulonglong2 u1 = *reinterpret_cast<const ulonglong2*>(p1);
    p.a0 += u0.x; p.a1 += u0.y; p.b0 += u1.x; p.b1 += u1.y;
  }
  return p;
}

// Adds bias and residual, if there are any
__device__ __forceinline__ void store(Pair q, int64_t* C, const int64_t* bias, const int64_t* res, long long e0, long long half_off, int column) {
  if (bias) {
    const longlong2 bv = *reinterpret_cast<const longlong2*>(bias + column);
    q.a0 += static_cast<u64>(bv.x);
    q.a1 += static_cast<u64>(bv.y);
  }
  if (res) {
    const ulonglong2 r0 = *reinterpret_cast<const ulonglong2*>(res + e0);
    const ulonglong2 r1 = *reinterpret_cast<const ulonglong2*>(res + half_off + e0);
    q.a0 += r0.x; q.a1 += r0.y;
    q.b0 += r1.x; q.b1 += r1.y;
  }
  *reinterpret_cast<ulonglong2*>(C + e0) = make_ulonglong2(q.a0, q.a1);
  *reinterpret_cast<ulonglong2*>(C + half_off + e0) = make_ulonglong2(q.b0, q.b1);
}

#ifndef MASKEDML_ENABLE_HWFIFO
#define KERNEL k_fin_ts_philox
__global__ void __launch_bounds__(256)
k_fin_ts_philox(const int64_t* __restrict__ partial, int64_t* __restrict__ C, const int64_t* __restrict__ bias, const int64_t* __restrict__ res,
                int M, int N, int parts, int log2_div, const int64_t* __restrict__ seeds, long long seed_off) {
  MaskBlock<PhiloxStream> mblk;
  const u64 seed = seeds ? static_cast<u64>(seeds[seed_off]) : 123ULL;
  const int Mhalf = M >> 1;
  const long long half_off = static_cast<long long>(Mhalf) * N;
  const size_t part_size = static_cast<size_t>(M) * N;
  const long long pairs = static_cast<long long>(Mhalf) * (N >> 1);
  for (long long g = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; g < pairs; g += static_cast<long long>(gridDim.x) * blockDim.x) {
    __shared__ unsigned int words[mask_fill_words<PhiloxStream, 1, 512>::value];
    mask_cta_fill<PhiloxStream, 1, 512>(words, mblk, seed, static_cast<u64>(g >> 8), 512);
    const long long e0 = g << 1;
    const int column = static_cast<int>(e0 % N);
    const Pair p = add_parts(partial, e0, half_off, part_size, parts);
    Pair q;
    ts::ts1_biased(words[2 * threadIdx.x], p.a0, p.b0, log2_div, &q.a0, &q.b0);
    ts::ts1_biased(words[2 * threadIdx.x + 1], p.a1, p.b1, log2_div, &q.a1, &q.b1);
    store(q, C, bias, res, e0, half_off, column);
  }
}
#else
#define KERNEL k_fin_ts_hwfifo
__global__ void __launch_bounds__(256)
k_fin_ts_hwfifo(const int64_t* __restrict__ partial, int64_t* __restrict__ C, const int64_t* __restrict__ bias, const int64_t* __restrict__ res,
                int M, int N, int parts, int log2_div, const int64_t* __restrict__ seeds, long long seed_off) {
  MaskBlock<HwFifoStream> mblk;
  const u64 seed = seeds ? static_cast<u64>(seeds[seed_off]) : 123ULL;
  const int Mhalf = M >> 1;
  const long long half_off = static_cast<long long>(Mhalf) * N;
  const size_t part_size = static_cast<size_t>(M) * N;
  const long long pairs = static_cast<long long>(Mhalf) * (N >> 1);
  for (long long g = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; g < pairs; g += static_cast<long long>(gridDim.x) * blockDim.x) {
    const long long e0 = g << 1;
    HwFifoStream st;
    mask_init(&st, mblk, seed, static_cast<u64>(e0), 0);
    const int column = static_cast<int>(e0 % N);
    const Pair p = add_parts(partial, e0, half_off, part_size, parts);
    Pair q;
    ts::ts1_biased_st(&st, p.a0, p.b0, log2_div, &q.a0, &q.b0);
    ts::ts1_biased_st(&st, p.a1, p.b1, log2_div, &q.a1, &q.b1);
    store(q, C, bias, res, e0, half_off, column);
  }
}
#endif

static void check(cudaError_t e) {
  if (e != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(e)); std::exit(1); }
}

static int64_t* random_array(size_t n, int bits) {
  static std::mt19937_64 generator(1);
  std::vector<int64_t> host(n);
  for (auto& x : host) x = static_cast<int64_t>(generator()) >> (63 - bits);
  int64_t* device;
  check(cudaMalloc(&device, n * sizeof(int64_t)));
  check(cudaMemcpy(device, host.data(), n * sizeof(int64_t), cudaMemcpyHostToDevice));
  return device;
}

int main() {
  constexpr int PARTS = 2;
  const struct { int rows, columns; } shapes[] = {{256, 4096}, {1024, 4096}, {256, 5120}};
  for (const auto [M, N] : shapes) {
    const size_t n = static_cast<size_t>(M) * N;
    int64_t *partial = random_array(PARTS * n, 30), *bias = random_array(N, 20), *seeds = random_array(1, 30), *C = random_array(n, 1);
    const int blocks = static_cast<int>(std::min<size_t>(4096, (n / 4 + 255) / 256));
    KERNEL<<<blocks, 256>>>(partial, C, bias, nullptr, M, N, PARTS, 16, seeds, 0);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    std::printf("%d x %d, %d parts: %d thread blocks\n", M, N, PARTS, blocks);
    for (int64_t* p : {partial, bias, seeds, C}) check(cudaFree(p));
  }
}

MASKEDML_AES_ROOT_DEFINE
