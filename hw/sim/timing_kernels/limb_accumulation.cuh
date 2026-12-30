// Tensor Core instructions with 64-bit limb accumulation, represented by instructions of the H100, and the timer and checks of all timing programs
//
// Carnevale-HW adds an 8-bit MMA that multiplies one pair of limbs over 64 columns of K, shifts the sums by 8 w bits and adds them to 64-bit accumulators.
// The GPU does not have this instruction. Its cost is represented by two existing 8-bit MMAs with K = 32, issued back to back, that add to the low words of
// complete 64-bit accumulators: the high words also stay in registers from the first to the last MMA. Nothing is shifted, so only the time of these kernels is meaningful.
// With -DEXACT=1 the same kernels shift and add with ordinary instructions, and the programs check the outputs instead of timing.
#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>
#ifndef CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
#define CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
#endif
#include <cute/arch/mma_sm90_desc.hpp>
#include <cute/arch/mma_sm90_gmma.hpp>
#include "maskedml_knobs.h"

#ifndef EXACT
#define EXACT 0
#endif
#define LIMB_LAUNCH_BOUNDS(threads, blocks) __launch_bounds__(threads, EXACT ? 1 : (blocks))

namespace limb {
using u32 = uint32_t;
using u64 = unsigned long long;

__device__ __forceinline__ void keep(u32& r) { asm volatile("" : "+r"(r)); }

// High words: loaded with an instruction that the compiler cannot remove, so that they take registers. ONE_ADDRESS: all threads load the same words.
template <bool ONE_ADDRESS = false, int N>
__device__ __forceinline__ void init_high_words(u32 (&hi)[N], u32 first_word = 0) {
#if EXACT
  #pragma unroll
  for (int r = 0; r < N; ++r) hi[r] = 0;
#else
  #pragma unroll
  for (int r = 0; r + 1 < N; r += 2)
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(hi[r]), "=r"(hi[r + 1]) : "r"((ONE_ADDRESS ? 0u : (threadIdx.x & 31u) * 8u) + (first_word + r) * 4u));
  if constexpr (ONE_ADDRESS) {
    #pragma unroll
    for (int r = 0; r < N; ++r) keep(hi[r]);
  }
#endif
}

// 64 x NT x 32, A in registers, B in shared memory with signed or unsigned bytes
#define LIMB_D8(o) d[o], d[(o) + 1], d[(o) + 2], d[(o) + 3], d[(o) + 4], d[(o) + 5], d[(o) + 6], d[(o) + 7]
#define LIMB_D32(o) LIMB_D8(o), LIMB_D8((o) + 8), LIMB_D8((o) + 16), LIMB_D8((o) + 24)
#define LIMB_RS(NT, ...) { \
    if constexpr (SIGNED_B) cute::SM90::GMMA::MMA_64x##NT##x32_S32U8S8_RS_TN::fma(a[0], a[1], a[2], a[3], b, __VA_ARGS__, cute::SM90::GMMA::ScaleOut::One); \
    else cute::SM90::GMMA::MMA_64x##NT##x32_S32U8U8_RS_TN::fma(a[0], a[1], a[2], a[3], b, __VA_ARGS__, cute::SM90::GMMA::ScaleOut::One); }
template <int NT, bool SIGNED_B = true>
__device__ __forceinline__ void wgmma32_rs(u32* d, const u32 (&a)[4], uint64_t b) {
  if constexpr (NT == 16) LIMB_RS(16, LIMB_D8(0))
  else if constexpr (NT == 32) LIMB_RS(32, LIMB_D8(0), LIMB_D8(8))
  else if constexpr (NT == 64) LIMB_RS(64, LIMB_D32(0))
  else if constexpr (NT == 128) LIMB_RS(128, LIMB_D32(0), LIMB_D32(32))
  else {
    static_assert(NT == 160, "NT");
    LIMB_RS(160, LIMB_D32(0), LIMB_D32(32), LIMB_D8(64), LIMB_D8(72))
  }
}

// The same with both operands in shared memory
template <int NT>
__device__ __forceinline__ void wgmma32_ss(u32* d, uint64_t a, uint64_t b) {
  namespace G = cute::SM90::GMMA; constexpr auto one = G::ScaleOut::One;
  static_assert(NT == 192, "NT");
  G::MMA_64x192x32_S32U8S8_SS_TN::fma(a, b, LIMB_D32(0), LIMB_D32(32), LIMB_D32(64), one);
}

// Descriptor of a tile in shared memory with rows of 64 bytes
__device__ __forceinline__ uint64_t desc_sw64(uint32_t smem_addr) {
  cute::GmmaDescriptor d;
  d.desc_ = 0;
  d.bitfield.start_address_ = static_cast<uint16_t>((smem_addr >> 4) & 0x3FFF);
  d.bitfield.leading_byte_offset_ = 1;
  d.bitfield.stride_byte_offset_ = 512u >> 4;
  d.bitfield.base_offset_ = 0;
  d.bitfield.layout_type_ = static_cast<uint8_t>(cute::SM90::GMMA::LayoutType::B64);
  return d.desc_;
}

// Adds the sums f, shifted by 8 w bits, to the accumulators
template <int N>
__device__ __forceinline__ void add_shifted(u32* lo, u32* hi, u32 (&f)[N], int w) {
  #pragma unroll
  for (int r = 0; r < N; ++r) {
    cute::warpgroup_fence_operand(f[r]);
    const u64 acc = ((static_cast<u64>(hi[r]) << 32) | lo[r]) + (static_cast<u64>(static_cast<int64_t>(static_cast<int32_t>(f[r]))) << (8 * w));
    lo[r] = static_cast<u32>(acc); hi[r] = static_cast<u32>(acc >> 32);
  }
}

// One instruction with limb accumulation: limbs i and j with w = i + j, 64 x NT outputs, 64 columns of K in two halves
#if EXACT
template <int NT, class F>
__device__ __forceinline__ void mma64(u32* lo, u32* hi, int w, F&& both_halves) {
  u32 f[NT / 2];
  #pragma unroll
  for (int r = 0; r < NT / 2; ++r) { f[r] = 0; cute::warpgroup_fence_operand(f[r]); }
  cute::warpgroup_arrive();
  both_halves(f);
  cute::warpgroup_commit_batch();
  cute::warpgroup_wait<0>();
  add_shifted(lo, hi, f, w);
}
#else
template <int NT, class F> __device__ __forceinline__ void mma64(u32* lo, u32*, int, F&& both_halves) { both_halves(lo); }
#endif
template <int NT, bool SIGNED_B = true>
__device__ __forceinline__ void mma64_rs(u32* lo, u32* hi, int w, const u32 (&a0)[4], const u32 (&a1)[4], uint64_t b0, uint64_t b1) {
  mma64<NT>(lo, hi, w, [&](u32* d) { wgmma32_rs<NT, SIGNED_B>(d, a0, b0); wgmma32_rs<NT, SIGNED_B>(d, a1, b1); });
}
template <int NT>
__device__ __forceinline__ void mma64_ss(u32* lo, u32* hi, int w, uint64_t a, uint64_t b) {
  mma64<NT>(lo, hi, w, [&](u32* d) { wgmma32_ss<NT>(d, a, b); wgmma32_ss<NT>(d, a + 2u, b + 2u); });
}

// Host: errors, memory, median time of a launch
inline void check(cudaError_t e) {
  if (e != cudaSuccess) { fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(e)); exit(1); }
}
inline void check(int e) { check(static_cast<cudaError_t>(e)); }

template <class T>
struct Buffer {
  T* p = nullptr;
  explicit Buffer(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
  Buffer(const Buffer&) = delete;
  ~Buffer() { cudaFree(p); }
  operator T*() const { return p; }
};

inline double time_us(const std::function<void()>& launch) {
  static cudaEvent_t start = nullptr, end = nullptr;
  if (!start) { check(cudaEventCreate(&start)); check(cudaEventCreate(&end)); }
  float ms = 0;
  check(cudaEventRecord(start));
  launch();
  check(cudaEventRecord(end)); check(cudaEventSynchronize(end)); check(cudaEventElapsedTime(&ms, start, end));
  return 1000.0 * ms;
}

// Median times of launches that take turns, in reverse order every second time
inline std::vector<double> median_us(const std::vector<std::function<void()>>& launches, int warmup, int runs) {
  const int n = static_cast<int>(launches.size());
  std::vector<std::vector<double>> us(n);
  for (int r = -warmup; r < runs; ++r) {
    if (r == 0) check(cudaDeviceSynchronize());
    for (int i = 0; i < n; ++i) {
      const int j = r > 0 && (r & 1) ? n - 1 - i : i;
      if (r < 0) launches[j](); else us[j].push_back(time_us(launches[j]));
    }
  }
  std::vector<double> m;
  for (auto& v : us) { std::sort(v.begin(), v.end()); m.push_back(v[v.size() / 2]); }
  return m;
}
inline double median_us(const std::function<void()>& launch) { return median_us(std::vector<std::function<void()>>{launch}, 10, 30)[0]; }

// Two shares of small random numbers; triangle > 0: matrices with so many columns that are 0 above the diagonal
__global__ void fill_shares(int64_t* x, long long n, u64 seed, int triangle) {
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<long long>(gridDim.x) * blockDim.x) {
    u64 h = (static_cast<u64>(i) + seed) * 0x9e3779b97f4a7c15ULL;
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 31;
    const u64 share = h * 0x94d049bb133111ebULL, value = h % 20001ULL - 10000ULL;
    const bool zero = triangle && i % triangle > (i / triangle) % triangle;
    x[i] = zero ? 0 : static_cast<int64_t>(share); x[n + i] = zero ? 0 : static_cast<int64_t>(value - share);
  }
}
inline void shares(int64_t* x, long long n, u64 seed, int triangle = 0) { fill_shares<<<512, 256>>>(x, n, seed, triangle); check(cudaDeviceSynchronize()); }

// Outputs that differ, in the lowest bits given by mask. share: distance of the second share, whose sum with the first is compared (0: no shares).
// triangle > 0: only outputs on and below the diagonal of matrices with so many columns. tolerance: allowed difference (truncation with other random numbers)
__global__ void count_different(const int64_t* a, const int64_t* b, long long n, long long share, int triangle, u64 mask, u64 tolerance, int* count) {
  int wrong = 0;
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<long long>(gridDim.x) * blockDim.x)
    if (!(triangle && i % triangle > (i / triangle) % triangle)
        && ((static_cast<u64>(a[i]) - static_cast<u64>(b[i]) + (share ? static_cast<u64>(a[share + i]) - static_cast<u64>(b[share + i]) : 0) + tolerance) & mask) > 2 * tolerance) ++wrong;
  if (wrong) atomicAdd(count, wrong);
}
inline int different(const int64_t* a, const int64_t* b, long long n, long long share, int triangle = 0, u64 mask = ~0ULL, u64 tolerance = 0) {
  Buffer<int> count(1);
  int c = 0;
  check(cudaMemset(count, 0, sizeof(int)));
  count_different<<<512, 256>>>(a, b, n, share, triangle, mask, tolerance, count);
  check(cudaMemcpy(&c, count, sizeof(int), cudaMemcpyDeviceToHost));
  return c;
}
}  // namespace limb
