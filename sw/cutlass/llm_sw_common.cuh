// wgmma instructions and memory accesses for llm_sw_pv_kouter.cu
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#ifndef CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
#define CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
#endif
#include <cute/arch/mma_sm90_gmma.hpp>
#include <cute/arch/mma_sm90_desc.hpp>
#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/copy_sm80.hpp>
#define LLMSW_HD __host__ __device__ __forceinline__
#else
#define LLMSW_HD inline
#endif

namespace llmsw {
using u8  = uint8_t;
using s8  = int8_t;
using u32 = uint32_t;
using u64 = unsigned long long;

// Barriers for the compiler: a mask is applied before the shares are combined
#if defined(__CUDACC__)
__device__ __forceinline__ u64 opaque_add_u64(u64 a, u64 b) {
  u64 r;
  asm volatile("add.u64 %0, %1, %2;" : "=l"(r) : "l"(a), "l"(b));
  return r;
}

__device__ __forceinline__ u64 opaque_sub_u64(u64 a, u64 b) {
  u64 r;
  asm volatile("sub.u64 %0, %1, %2;" : "=l"(r) : "l"(a), "l"(b));
  return r;
}

__device__ __forceinline__ int swiz32_byte_off(int r, int k) {
  return ((r >> 3) << 8) + ((r & 7) << 5) + (k ^ ((r & 4) << 2));
}

__device__ __forceinline__ int swiz32_16b_off(int r, int c16) {
  return ((r >> 3) << 8) + ((r & 7) << 5) + ((c16 ^ ((r >> 2) & 1)) << 4);
}

__device__ __forceinline__ uint64_t make_desc_sw32(const void* smem_ptr) {
  cute::GmmaDescriptor d;
  d.desc_ = 0;
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  d.bitfield.start_address_       = static_cast<uint16_t>((addr >> 4) & 0x3FFF);
  d.bitfield.leading_byte_offset_ = 1;
  d.bitfield.stride_byte_offset_  = 16;
  d.bitfield.base_offset_         = 0;
  d.bitfield.layout_type_         = static_cast<uint8_t>(cute::SM90::GMMA::LayoutType::B32);
  return d.desc_;
}

__device__ __forceinline__ uint64_t desc_add_bytes(uint64_t desc, uint32_t delta_bytes) {
  return desc + static_cast<uint64_t>(delta_bytes >> 4);
}

// Synchronization of a warpgroup, and loads of 64-bit words as limbs
__device__ __forceinline__ void wg_arrive() { cute::warpgroup_arrive(); }
__device__ __forceinline__ void wg_commit() { cute::warpgroup_commit_batch(); }
template <int N> __device__ __forceinline__ void wg_wait() { cute::warpgroup_wait<N>(); }

template <int K>
__device__ __forceinline__ void fence_regs(u32 (&r)[K]) {
  #pragma unroll
  for (int i = 0; i < K; ++i) cute::warpgroup_fence_operand(r[i]);
}

__device__ __forceinline__ void fence_rA(u32 (&a)[4]) {
  cute::warpgroup_fence_operand(a[0]);
  cute::warpgroup_fence_operand(a[1]);
  cute::warpgroup_fence_operand(a[2]);
  cute::warpgroup_fence_operand(a[3]);
}

struct PrefetchA {
  uint4 r0k0_a, r0k0_b;
  uint4 r1k0_a, r1k0_b;
  uint4 r0k1_a, r0k1_b;
  uint4 r1k1_a, r1k1_b;
};

__device__ __forceinline__ void load_prefetch_a(
    PrefetchA& p, const int64_t* __restrict__ row0_ptr,
    const int64_t* __restrict__ row1_ptr, int k_base, int t) {
  const int k0 = k_base + (t << 2);
  const int k1 = k0 + 16;
  p.r0k0_a = *reinterpret_cast<const uint4*>(row0_ptr + k0);
  p.r0k0_b = *reinterpret_cast<const uint4*>(row0_ptr + k0 + 2);
  p.r1k0_a = *reinterpret_cast<const uint4*>(row1_ptr + k0);
  p.r1k0_b = *reinterpret_cast<const uint4*>(row1_ptr + k0 + 2);
  p.r0k1_a = *reinterpret_cast<const uint4*>(row0_ptr + k1);
  p.r0k1_b = *reinterpret_cast<const uint4*>(row0_ptr + k1 + 2);
  p.r1k1_a = *reinterpret_cast<const uint4*>(row1_ptr + k1);
  p.r1k1_b = *reinterpret_cast<const uint4*>(row1_ptr + k1 + 2);
}

// Limbs of four 64-bit words
__device__ __forceinline__ void unpack4_u64_to_8limbs(
    uint4 qa, uint4 qb,
    u32& l0, u32& l1, u32& l2, u32& l3,
    u32& l4, u32& l5, u32& l6, u32& l7) {
  const u32 p01_lo = __byte_perm(qa.x, qa.z, 0x5140);
  const u32 p01_hi = __byte_perm(qa.x, qa.z, 0x7362);
  const u32 p23_lo = __byte_perm(qb.x, qb.z, 0x5140);
  const u32 p23_hi = __byte_perm(qb.x, qb.z, 0x7362);
  l0 = __byte_perm(p01_lo, p23_lo, 0x5410);
  l1 = __byte_perm(p01_lo, p23_lo, 0x7632);
  l2 = __byte_perm(p01_hi, p23_hi, 0x5410);
  l3 = __byte_perm(p01_hi, p23_hi, 0x7632);

  const u32 q01_lo = __byte_perm(qa.y, qa.w, 0x5140);
  const u32 q01_hi = __byte_perm(qa.y, qa.w, 0x7362);
  const u32 q23_lo = __byte_perm(qb.y, qb.w, 0x5140);
  const u32 q23_hi = __byte_perm(qb.y, qb.w, 0x7362);
  l4 = __byte_perm(q01_lo, q23_lo, 0x5410);
  l5 = __byte_perm(q01_lo, q23_lo, 0x7632);
  l6 = __byte_perm(q01_hi, q23_hi, 0x5410);
  l7 = __byte_perm(q01_hi, q23_hi, 0x7632);
}

__device__ __forceinline__ void unpack_prefetch_to_rA(
    const PrefetchA& p, u32 (&rA)[8][4]) {
  unpack4_u64_to_8limbs(p.r0k0_a, p.r0k0_b,
      rA[0][0], rA[1][0], rA[2][0], rA[3][0], rA[4][0], rA[5][0], rA[6][0], rA[7][0]);
  unpack4_u64_to_8limbs(p.r1k0_a, p.r1k0_b,
      rA[0][1], rA[1][1], rA[2][1], rA[3][1], rA[4][1], rA[5][1], rA[6][1], rA[7][1]);
  unpack4_u64_to_8limbs(p.r0k1_a, p.r0k1_b,
      rA[0][2], rA[1][2], rA[2][2], rA[3][2], rA[4][2], rA[5][2], rA[6][2], rA[7][2]);
  unpack4_u64_to_8limbs(p.r1k1_a, p.r1k1_b,
      rA[0][3], rA[1][3], rA[2][3], rA[3][3], rA[4][3], rA[5][3], rA[6][3], rA[7][3]);
}

// wgmma instructions and copies into shared memory
using ScaleOut = cute::SM90::GMMA::ScaleOut;

__device__ __forceinline__ void wgmma_64x16x32_u8s8_rs(
    u32* d, const u32 (&a)[4], uint64_t desc_b, ScaleOut sc = ScaleOut::One) {
  cute::SM90::GMMA::MMA_64x16x32_S32U8S8_RS_TN::fma(
      a[0], a[1], a[2], a[3], desc_b,
      d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], sc);
}

__device__ __forceinline__ void wgmma_64x32x32_u8s8_rs(
    u32* d, const u32 (&a)[4], uint64_t desc_b, ScaleOut sc = ScaleOut::One) {
  cute::SM90::GMMA::MMA_64x32x32_S32U8S8_RS_TN::fma(
      a[0], a[1], a[2], a[3], desc_b,
      d[0],  d[1],  d[2],  d[3],  d[4],  d[5],  d[6],  d[7],
      d[8],  d[9],  d[10], d[11], d[12], d[13], d[14], d[15], sc);
}

__device__ __forceinline__ void cp_async_16b_uncond(void* smem_dst, const void* gmem_src) {
  uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src));
}

__device__ __forceinline__ void cp_async_16b(void* smem_dst, const void* gmem_src, bool pred) {
  uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile(
      "{\n"
      "  .reg .pred p;\n"
      "  setp.ne.b32 p, %2, 0;\n"
      "  @p cp.async.cg.shared.global [%0], [%1], 16;\n"
      "  @!p st.shared.v4.u32 [%0], {0, 0, 0, 0};\n"
      "}\n"
      :: "r"(saddr), "l"(gmem_src), "r"(int(pred)));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
#endif

template <int LVLS>
LLMSW_HD void decompose_balanced_s8(int64_t w, int8_t (&b)[LVLS]) {
  int64_t r = w;
  #pragma unroll
  for (int j = 0; j < LVLS; ++j) {
    int32_t bj = static_cast<int32_t>(((r + 128) & 255) - 128);
    b[j] = static_cast<int8_t>(bj);
    r = (r - bj) >> 8;
  }
}

LLMSW_HD u64 horner_s32_to_u64(
    u32 s0, u32 s1, u32 s2, u32 s3, u32 s4, u32 s5, u32 s6, u32 s7) {
  u64 acc = static_cast<u64>(static_cast<int64_t>(static_cast<int32_t>(s7)));
  acc = (acc << 8) + static_cast<u64>(static_cast<int64_t>(static_cast<int32_t>(s6)));
  acc = (acc << 8) + static_cast<u64>(static_cast<int64_t>(static_cast<int32_t>(s5)));
  acc = (acc << 8) + static_cast<u64>(static_cast<int64_t>(static_cast<int32_t>(s4)));
  acc = (acc << 8) + static_cast<u64>(static_cast<int64_t>(static_cast<int32_t>(s3)));
  acc = (acc << 8) + static_cast<u64>(static_cast<int64_t>(static_cast<int32_t>(s2)));
  acc = (acc << 8) + static_cast<u64>(static_cast<int64_t>(static_cast<int32_t>(s1)));
  acc = (acc << 8) + static_cast<u64>(static_cast<int64_t>(static_cast<int32_t>(s0)));
  return acc;
}

LLMSW_HD void causal_pv_ktile_bounds(
    int cta_m, int M, int K, int tm_tile, int blk_k, long long start_val, bool has_starts,
    int& glo_out, int& geff_out) {
  const int g = K / blk_k;
  long long ke = static_cast<long long>(K - M) + static_cast<long long>(cta_m + 1) * tm_tile;
  if (ke > K) ke = K;
  int ge = static_cast<int>((ke + blk_k - 1) / blk_k);
  int geff = (ge < 1) ? 1 : (ge > g ? g : ge);
  int glo = 0;
  if (has_starts) {
    long long lo = start_val;
    const long long bmin = static_cast<long long>(K - M) + static_cast<long long>(cta_m) * tm_tile;
    if (lo > bmin) lo = bmin;
    if (lo < 0) lo = 0;
    glo = static_cast<int>(lo / blk_k);
    if (glo >= geff) glo = geff - 1;
    if (glo < 0) glo = 0;
  }
  glo_out = glo;
  geff_out = geff;
}

}  // namespace llmsw
