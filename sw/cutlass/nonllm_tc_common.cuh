// wgmma instructions and memory accesses for the BERT and ResNet-20 kernels
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#ifndef CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
#define CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
#endif
#include <cute/arch/mma_sm90_gmma.hpp>
#include <cute/arch/mma_sm90_desc.hpp>
#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/copy_sm80.hpp>
#define NONLLM_HD __host__ __device__ __forceinline__
#else
#define NONLLM_HD inline
#endif

namespace nonllm_tc {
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

__device__ __forceinline__ u64 pin_bar_u64(u64 x) {
  unsigned int xl = static_cast<unsigned int>(x);
  unsigned int xh = static_cast<unsigned int>(x >> 32);
  unsigned int rl, rh;
  asm volatile("prmt.b32 %0, %2, 0, 0x3210;\n\tprmt.b32 %1, %3, 0, 0x3210;"
               : "=r"(rl), "=r"(rh) : "r"(xl), "r"(xh));
  return (static_cast<u64>(rh) << 32) | static_cast<u64>(rl);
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

// Synchronization of a warpgroup, and operand A in registers
__device__ __forceinline__ void wg_arrive() {
  cute::warpgroup_arrive();
}

__device__ __forceinline__ void wg_commit() {
  cute::warpgroup_commit_batch();
}

template <int N>
__device__ __forceinline__ void wg_wait() {
  cute::warpgroup_wait<N>();
}

template <int K>
__device__ __forceinline__ void fence_regs(u32 (&r)[K]) {
  #pragma unroll
  for (int i = 0; i < K; ++i) {
    cute::warpgroup_fence_operand(r[i]);
  }
}

__device__ __forceinline__ void fence_rA(u32 (&a)[4]) {
  cute::warpgroup_fence_operand(a[0]);
  cute::warpgroup_fence_operand(a[1]);
  cute::warpgroup_fence_operand(a[2]);
  cute::warpgroup_fence_operand(a[3]);
}

__device__ __forceinline__ void load_rA_sw32_ldsm(u32 (&a)[4], const u8* __restrict__ sA, int tid) {
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row  = (warp << 4) + (lane & 15);
  const int c16  = (lane >> 4); // 0 for lanes 0..15, 1 for lanes 16..31
  const void* ptr = sA + swiz32_16b_off(row, c16);
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
      : "r"(smem_addr));
}

// wgmma instructions
using ScaleOut = cute::SM90::GMMA::ScaleOut;

__device__ __forceinline__ void wgmma_64x32x32_u8u8_rs(
    u32* d, const u32 (&a)[4], uint64_t desc_b, ScaleOut sc = ScaleOut::One) {
  cute::SM90::GMMA::MMA_64x32x32_S32U8U8_RS_TN::fma(
      a[0], a[1], a[2], a[3], desc_b,
      d[0],  d[1],  d[2],  d[3],  d[4],  d[5],  d[6],  d[7],
      d[8],  d[9],  d[10], d[11], d[12], d[13], d[14], d[15], sc);
}

__device__ __forceinline__ void wgmma_64x32x32_u8u8_ss(
    u32* d, uint64_t desc_a, uint64_t desc_b, ScaleOut sc = ScaleOut::One) {
  cute::SM90::GMMA::MMA_64x32x32_S32U8U8_SS_TN::fma(
      desc_a, desc_b,
      d[0],  d[1],  d[2],  d[3],  d[4],  d[5],  d[6],  d[7],
      d[8],  d[9],  d[10], d[11], d[12], d[13], d[14], d[15], sc);
}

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

__device__ __forceinline__ void wgmma_64x48x32_u8s8_rs(
    u32* d, const u32 (&a)[4], uint64_t desc_b, ScaleOut sc = ScaleOut::One) {
  cute::SM90::GMMA::MMA_64x48x32_S32U8S8_RS_TN::fma(
      a[0], a[1], a[2], a[3], desc_b,
      d[0],  d[1],  d[2],  d[3],  d[4],  d[5],  d[6],  d[7],
      d[8],  d[9],  d[10], d[11], d[12], d[13], d[14], d[15],
      d[16], d[17], d[18], d[19], d[20], d[21], d[22], d[23], sc);
}

// Copies into shared memory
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

__device__ __forceinline__ void cp_async_16b_uncond(void* smem_dst, const void* gmem_src) {
  uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src));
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
NONLLM_HD void decompose_balanced_s8(int64_t w, int8_t (&b)[LVLS]) {
  int64_t r = w;
  #pragma unroll
  for (int j = 0; j < LVLS; ++j) {
    int32_t bj = static_cast<int32_t>(((r + 128) & 255) - 128);
    b[j] = static_cast<int8_t>(bj);
    r = (r - bj) >> 8;
  }
}

NONLLM_HD u64 horner_u32_to_u64(
    u32 s0, u32 s1, u32 s2, u32 s3, u32 s4, u32 s5, u32 s6, u32 s7) {
  u64 acc = static_cast<u64>(s7);
  acc = (acc << 8) + static_cast<u64>(s6);
  acc = (acc << 8) + static_cast<u64>(s5);
  acc = (acc << 8) + static_cast<u64>(s4);
  acc = (acc << 8) + static_cast<u64>(s3);
  acc = (acc << 8) + static_cast<u64>(s2);
  acc = (acc << 8) + static_cast<u64>(s1);
  acc = (acc << 8) + static_cast<u64>(s0);
  return acc;
}

NONLLM_HD u64 horner_s32_to_u64(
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

NONLLM_HD void clayout_coord(int tid, int r, int& row, int& col) {
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int t    = lane & 3;
  const int c    = r >> 2;
  const int v1   = (r >> 1) & 1;
  const int v0   = r & 1;
  row = (warp << 4) + g + (v1 << 3);
  col = (c << 3) + (t << 1) + v0;
}

} // namespace nonllm_tc
