// wgmma GEMM whose inner dimension is divided among several thread blocks (H100)
#include "aes_root.cuh"
#include "mask_stream.cuh"
#include "trunc_ts.cuh"
#include <cstdint>
#include <mutex>

#include <cuda_runtime.h>
#include <cute/atom/mma_atom.hpp>

#include "wgmma_limb_common.cuh"

static constexpr int WGL_NL = 8;

namespace wgl_sk {
using u32 = uint32_t;
using u64 = unsigned long long;

__device__ __forceinline__ u64 sk_sext64(u32 v) {
  return static_cast<u64>(static_cast<long long>(static_cast<int>(v)));
}

__device__ __forceinline__ void sk_cp_async_16b_zfill(
    void* smem_dst, const void* gmem_src, bool pred) {
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  const int src_sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(saddr), "l"(gmem_src), "r"(src_sz));
}

__device__ __forceinline__ void sk_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void sk_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ uint64_t sk_make_desc_sw128(const void* smem_ptr) {
  cute::GmmaDescriptor d;
  d.desc_ = 0;
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  d.bitfield.start_address_       = static_cast<uint16_t>((addr >> 4) & 0x3FFF);
  d.bitfield.leading_byte_offset_ = 1;
  d.bitfield.stride_byte_offset_  = 64;
  d.bitfield.base_offset_         = 0;
  d.bitfield.layout_type_         = static_cast<uint8_t>(cute::SM90::GMMA::LayoutType::B128);
  return d.desc_;
}

__device__ __forceinline__ uint64_t sk_make_desc_sw64(const void* smem_ptr) {
  cute::GmmaDescriptor d;
  d.desc_ = 0;
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  d.bitfield.start_address_       = static_cast<uint16_t>((addr >> 4) & 0x3FFF);
  d.bitfield.leading_byte_offset_ = 1;
  d.bitfield.stride_byte_offset_  = 32;
  d.bitfield.base_offset_         = 0;
  d.bitfield.layout_type_         = static_cast<uint8_t>(cute::SM90::GMMA::LayoutType::B64);
  return d.desc_;
}

__device__ __forceinline__ uint64_t sk_desc_add_bytes(uint64_t desc, uint32_t bytes) {
  return desc + static_cast<uint64_t>(bytes >> 4);
}

__device__ __forceinline__ void sk_fence_rA(u32 (&a)[4]) {
  asm volatile("" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3]) :: "memory");
}

template <int K>
__device__ __forceinline__ void sk_fence_acc(u32 (&d)[K]) {
  #pragma unroll
  for (int i = 0; i < K; ++i) cute::warpgroup_fence_operand(d[i]);
}

__device__ __forceinline__ void sk_load_a_limb(
    const int8_t* __restrict__ row0, const int8_t* __restrict__ row1,
    int k_base, int t, u32 (&dst)[4]) {
  const int k0 = k_base + (t << 2);
  dst[0] = *reinterpret_cast<const u32*>(row0 + k0);
  dst[1] = *reinterpret_cast<const u32*>(row1 + k0);
  dst[2] = *reinterpret_cast<const u32*>(row0 + k0 + 16);
  dst[3] = *reinterpret_cast<const u32*>(row1 + k0 + 16);
}

__device__ __forceinline__ void sk_wgmma_64x32x32_s8s8_rs(
    u32* d, const u32 (&a)[4], uint64_t desc_b) {
  cute::SM90::GMMA::MMA_64x32x32_S32S8S8_RS_TN::fma(
      a[0], a[1], a[2], a[3], desc_b,
      d[0],  d[1],  d[2],  d[3],  d[4],  d[5],  d[6],  d[7],
      d[8],  d[9],  d[10], d[11], d[12], d[13], d[14], d[15],
      cute::SM90::GMMA::ScaleOut::One);
}

__device__ __forceinline__ void sk_wgmma_64x64x32_s8s8_rs(
    u32* d, const u32 (&a)[4], uint64_t desc_b) {
  cute::SM90::GMMA::MMA_64x64x32_S32S8S8_RS_TN::fma(
      a[0], a[1], a[2], a[3], desc_b,
      d[0],  d[1],  d[2],  d[3],  d[4],  d[5],  d[6],  d[7],
      d[8],  d[9],  d[10], d[11], d[12], d[13], d[14], d[15],
      d[16], d[17], d[18], d[19], d[20], d[21], d[22], d[23],
      d[24], d[25], d[26], d[27], d[28], d[29], d[30], d[31],
      cute::SM90::GMMA::ScaleOut::One);
}

template <int LVLS, int WGS>
__global__ void __launch_bounds__(128 * WGS, (WGS == 1 ? 2 : 1))
gemm_s8limb_exact_sk_wgmma_nt32_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    u64* __restrict__ Cacc,
    int M, int K, int N, int splitk) {
  static_assert(WGS == 1 || WGS == 2, "WGS must be 1 or 2");
  constexpr int NT = 32;
  constexpr int BLK_K = 128;
  constexpr size_t LVL_BYTES = static_cast<size_t>(NT) * BLK_K;
  constexpr size_t STAGE_BYTES = static_cast<size_t>(LVLS) * LVL_BYTES;

  extern __shared__ __align__(1024) int8_t sB_base[];

  const int tid  = static_cast<int>(threadIdx.x);
  const int wg   = tid >> 7;
  const int ltid = tid & 127;
  const int warp = ltid >> 5, lane = ltid & 31, g = lane >> 2, t = lane & 3;

  const int cta_m = static_cast<int>(blockIdx.x);
  const int cta_n = static_cast<int>(blockIdx.y);
  const int sp    = static_cast<int>(blockIdx.z);
  const int n0    = cta_n * NT;

  const int k_blks = K >> 7;
  const int blks_per_sp = (k_blks + splitk - 1) / splitk;
  const int kb_beg = sp * blks_per_sp;
  int kb_end = kb_beg + blks_per_sp;
  if (kb_end > k_blks) kb_end = k_blks;
  if (kb_beg >= kb_end) return;

  const int n_steps = kb_end - kb_beg;
  const int m_r0 = cta_m * (64 * WGS) + (wg << 6) + (warp << 4) + g;
  const int m_r1 = m_r0 + 8;
  const int safe_m0 = (m_r0 < M) ? m_r0 : 0;
  const int safe_m1 = (m_r1 < M) ? m_r1 : 0;
  const long long plane_a = static_cast<long long>(M) * K;
  const int8_t* a_row0 = A + static_cast<long long>(safe_m0) * K;
  const int8_t* a_row1 = A + static_cast<long long>(safe_m1) * K;

  auto load_sB = [&](int st_idx, int kb_abs) {
    int8_t* dst_st = sB_base + static_cast<size_t>(st_idx) * STAGE_BYTES;
    constexpr int nthreads = 128 * WGS;
    constexpr int total_vecs = static_cast<int>(STAGE_BYTES >> 4);
    const long long k_off = static_cast<long long>(kb_abs) << 7;
    #pragma unroll
    for (int v = tid; v < total_vecs; v += nthreads) {
      const int lvl    = v >> 8;
      const int in_lvl = v & 255;
      const int r      = in_lvl >> 3;
      const int c16    = in_lvl & 7;
      const int gn     = n0 + r;
      const bool pred  = (gn < N);
      const int safe_n = pred ? gn : 0;
      const int8_t* src = B + (static_cast<long long>(lvl) * N + safe_n) * K + k_off + (c16 << 4);
      const int smem_off = (r << 7) | ((c16 ^ (r & 7)) << 4);
      sk_cp_async_16b_zfill(dst_st + static_cast<size_t>(lvl) * LVL_BYTES + smem_off, src, pred);
    }
  };

  load_sB(0, kb_beg);
  sk_cp_async_commit();
  if (1 < n_steps) load_sB(1, kb_beg + 1);
  sk_cp_async_commit();

  u32 S[8][16];
  #pragma unroll
  for (int d = 0; d < 8; ++d) {
    #pragma unroll
    for (int r = 0; r < 16; ++r) S[d][r] = 0u;
  }

  int step = 0;
  do {
    const int st = step & 3;
    sk_cp_async_wait<1>();
    __syncthreads();
    if (step + 2 < n_steps) load_sB((step + 2) & 3, kb_beg + step + 2);
    sk_cp_async_commit();

    const int8_t* sB_cur = sB_base + static_cast<size_t>(st) * STAGE_BYTES;
    const uint64_t db0_base = sk_make_desc_sw128(sB_cur);
    const uint64_t db1_base = sk_make_desc_sw128(sB_cur + LVL_BYTES);
    const uint64_t db2_base = (LVLS == 3) ? sk_make_desc_sw128(sB_cur + 2ULL * LVL_BYTES) : 0ULL;

    #pragma unroll 1
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t k_sub_bytes = static_cast<uint32_t>(ks << 5);
      const uint64_t db0 = sk_desc_add_bytes(db0_base, k_sub_bytes);
      const uint64_t db1 = sk_desc_add_bytes(db1_base, k_sub_bytes);
      const uint64_t db2 = (LVLS == 3) ? sk_desc_add_bytes(db2_base, k_sub_bytes) : 0ULL;
      const int k_abs = ((kb_beg + step) << 7) + (ks << 5);

      u32 rA[8][4];
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        sk_load_a_limb(a_row0 + i * plane_a, a_row1 + i * plane_a, k_abs, t, rA[i]);
        asm volatile("" : "+r"(rA[i][0]), "+r"(rA[i][1]), "+r"(rA[i][2]), "+r"(rA[i][3]));
      }
      #pragma unroll
      for (int d = 0; d < 8; ++d) sk_fence_acc(S[d]);

      if constexpr (LVLS == 2) {
        cute::warpgroup_arrive();
        sk_wgmma_64x32x32_s8s8_rs(S[0], rA[0], db0); sk_wgmma_64x32x32_s8s8_rs(S[1], rA[0], db1);
        sk_wgmma_64x32x32_s8s8_rs(S[2], rA[2], db0); sk_wgmma_64x32x32_s8s8_rs(S[3], rA[2], db1);
        sk_wgmma_64x32x32_s8s8_rs(S[4], rA[4], db0); sk_wgmma_64x32x32_s8s8_rs(S[5], rA[4], db1);
        sk_wgmma_64x32x32_s8s8_rs(S[6], rA[6], db0); sk_wgmma_64x32x32_s8s8_rs(S[7], rA[6], db1);
        cute::warpgroup_commit_batch();

        cute::warpgroup_arrive();
        sk_wgmma_64x32x32_s8s8_rs(S[1], rA[1], db0); sk_wgmma_64x32x32_s8s8_rs(S[2], rA[1], db1);
        sk_wgmma_64x32x32_s8s8_rs(S[3], rA[3], db0); sk_wgmma_64x32x32_s8s8_rs(S[4], rA[3], db1);
        sk_wgmma_64x32x32_s8s8_rs(S[5], rA[5], db0); sk_wgmma_64x32x32_s8s8_rs(S[6], rA[5], db1);
        sk_wgmma_64x32x32_s8s8_rs(S[7], rA[7], db0);
        cute::warpgroup_commit_batch();
      } else {
        cute::warpgroup_arrive();
        sk_wgmma_64x32x32_s8s8_rs(S[0], rA[0], db0); sk_wgmma_64x32x32_s8s8_rs(S[1], rA[0], db1); sk_wgmma_64x32x32_s8s8_rs(S[2], rA[0], db2);
        sk_wgmma_64x32x32_s8s8_rs(S[3], rA[3], db0); sk_wgmma_64x32x32_s8s8_rs(S[4], rA[3], db1); sk_wgmma_64x32x32_s8s8_rs(S[5], rA[3], db2);
        sk_wgmma_64x32x32_s8s8_rs(S[6], rA[6], db0); sk_wgmma_64x32x32_s8s8_rs(S[7], rA[6], db1);
        cute::warpgroup_commit_batch();

        cute::warpgroup_arrive();
        sk_wgmma_64x32x32_s8s8_rs(S[1], rA[1], db0); sk_wgmma_64x32x32_s8s8_rs(S[2], rA[1], db1); sk_wgmma_64x32x32_s8s8_rs(S[3], rA[1], db2);
        sk_wgmma_64x32x32_s8s8_rs(S[4], rA[4], db0); sk_wgmma_64x32x32_s8s8_rs(S[5], rA[4], db1); sk_wgmma_64x32x32_s8s8_rs(S[6], rA[4], db2);
        sk_wgmma_64x32x32_s8s8_rs(S[7], rA[7], db0);
        cute::warpgroup_commit_batch();

        cute::warpgroup_arrive();
        sk_wgmma_64x32x32_s8s8_rs(S[2], rA[2], db0); sk_wgmma_64x32x32_s8s8_rs(S[3], rA[2], db1); sk_wgmma_64x32x32_s8s8_rs(S[4], rA[2], db2);
        sk_wgmma_64x32x32_s8s8_rs(S[5], rA[5], db0); sk_wgmma_64x32x32_s8s8_rs(S[6], rA[5], db1); sk_wgmma_64x32x32_s8s8_rs(S[7], rA[5], db2);
        cute::warpgroup_commit_batch();
      }
      cute::warpgroup_wait<0>();
      #pragma unroll
      for (int d = 0; d < 8; ++d) sk_fence_acc(S[d]);
    }
  } while (++step < n_steps);
  sk_cp_async_wait<0>();

  __syncthreads();
  constexpr int CTA_THR = 128 * WGS;
  u64* sOut = reinterpret_cast<u64*>(sB_base);
  #pragma unroll
  for (int r = 0; r < 16; ++r) {
    sOut[static_cast<size_t>(r) * CTA_THR + tid] = sk_sext64(S[7][r]);
  }
  #pragma unroll
  for (int d = 6; d >= 0; --d) {
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const size_t idx = static_cast<size_t>(r) * CTA_THR + tid;
      sOut[idx] = (sOut[idx] << 8) + sk_sext64(S[d][r]);
    }
  }

  if (m_r0 < M) {
    u64* c_r0 = Cacc + static_cast<long long>(m_r0) * N;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int col0 = n0 + (c << 3) + (t << 1);
      if (col0 < N)     atomicAdd(c_r0 + col0,     sOut[static_cast<size_t>(c*4+0) * CTA_THR + tid]);
      if (col0 + 1 < N) atomicAdd(c_r0 + col0 + 1, sOut[static_cast<size_t>(c*4+1) * CTA_THR + tid]);
    }
  }
  if (m_r1 < M) {
    u64* c_r1 = Cacc + static_cast<long long>(m_r1) * N;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int col0 = n0 + (c << 3) + (t << 1);
      if (col0 < N)     atomicAdd(c_r1 + col0,     sOut[static_cast<size_t>(c*4+2) * CTA_THR + tid]);
      if (col0 + 1 < N) atomicAdd(c_r1 + col0 + 1, sOut[static_cast<size_t>(c*4+3) * CTA_THR + tid]);
    }
  }
}

template <int LVLS, int WGS>
__global__ void __launch_bounds__(128 * WGS, (WGS == 1 ? 2 : 1))
gemm_s8limb_exact_sk_wgmma_nt64_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    u64* __restrict__ Cacc,
    int M, int K, int N, int splitk) {
  constexpr int NT = 64;
  constexpr int BLK_K = 64;
  constexpr int STAGES = 4;
  constexpr int NREGS = 32;
  constexpr size_t LVL_BYTES = static_cast<size_t>(NT) * BLK_K;
  constexpr size_t STAGE_BYTES = static_cast<size_t>(LVLS) * LVL_BYTES;

  extern __shared__ __align__(1024) uint8_t smem_dyn[];
  int8_t* sB_base = reinterpret_cast<int8_t*>(smem_dyn);
  u64* sAcc64 = reinterpret_cast<u64*>(smem_dyn + STAGES * STAGE_BYTES);

  const int tid  = static_cast<int>(threadIdx.x);
  const int wg   = tid >> 7;
  const int ltid = tid & 127;
  const int warp = ltid >> 5, lane = ltid & 31, g = lane >> 2, t = lane & 3;

  const int cta_m = static_cast<int>(blockIdx.x);
  const int cta_n = static_cast<int>(blockIdx.y);
  const int sp    = static_cast<int>(blockIdx.z);
  const int n0    = cta_n * NT;

  const int k_blks = K >> 6;
  const int blks_per_sp = (k_blks + splitk - 1) / splitk;
  const int kb_beg = sp * blks_per_sp;
  int kb_end = kb_beg + blks_per_sp;
  if (kb_end > k_blks) kb_end = k_blks;
  if (kb_beg >= kb_end) return;

  const int n_steps = kb_end - kb_beg;
  const int m_r0 = cta_m * (64 * WGS) + (wg << 6) + (warp << 4) + g;
  const int m_r1 = m_r0 + 8;
  const int safe_m0 = (m_r0 < M) ? m_r0 : 0;
  const int safe_m1 = (m_r1 < M) ? m_r1 : 0;
  const long long plane_a = static_cast<long long>(M) * K;
  const int8_t* a_row0 = A + static_cast<long long>(safe_m0) * K;
  const int8_t* a_row1 = A + static_cast<long long>(safe_m1) * K;

  auto load_sB = [&](int st_idx, int kb_abs) {
    int8_t* dst_st = sB_base + static_cast<size_t>(st_idx) * STAGE_BYTES;
    constexpr int nthreads = 128 * WGS;
    constexpr int total_vecs = static_cast<int>(STAGE_BYTES >> 4);
    const long long k_off = static_cast<long long>(kb_abs) << 6;
    #pragma unroll
    for (int v = tid; v < total_vecs; v += nthreads) {
      const int lvl    = v >> 8;
      const int in_lvl = v & 255;
      const int r      = in_lvl >> 2;  // 0..63
      const int c16    = in_lvl & 3;   // 0..3
      const int gn     = n0 + r;
      const bool pred  = (gn < N);
      const int safe_n = pred ? gn : 0;
      const int8_t* src = B + (static_cast<long long>(lvl) * N + safe_n) * K + k_off + (c16 << 4);
      const int smem_off = (r << 6) | ((c16 ^ ((r >> 1) & 3)) << 4);
      sk_cp_async_16b_zfill(dst_st + static_cast<size_t>(lvl) * LVL_BYTES + smem_off, src, pred);
    }
  };

  u32 S[4][NREGS];
  u32 rA[2][4];

  // Limb pairs whose sum is 0 to 3
  #pragma unroll
  for (int d = 0; d < 4; ++d) {
    #pragma unroll
    for (int r = 0; r < NREGS; ++r) S[d][r] = 0u;
  }
  load_sB(0, kb_beg);
  sk_cp_async_commit();
  if (1 < n_steps) load_sB(1, kb_beg + 1);
  sk_cp_async_commit();

  for (int step = 0; step < n_steps; ++step) {
    const int st = step & 3;
    sk_cp_async_wait<1>();
    __syncthreads();
    if (step + 2 < n_steps) load_sB((step + 2) & 3, kb_beg + step + 2);
    sk_cp_async_commit();

    const int8_t* sB_cur = sB_base + static_cast<size_t>(st) * STAGE_BYTES;
    const uint64_t db0_base = sk_make_desc_sw64(sB_cur);
    const uint64_t db1_base = sk_make_desc_sw64(sB_cur + LVL_BYTES);
    const uint64_t db2_base = (LVLS == 3) ? sk_make_desc_sw64(sB_cur + 2ULL * LVL_BYTES) : 0ULL;

    #pragma unroll 1
    for (int ks = 0; ks < 2; ++ks) {
      const uint32_t k_sub_bytes = static_cast<uint32_t>(ks << 5);
      const uint64_t db0 = sk_desc_add_bytes(db0_base, k_sub_bytes);
      const uint64_t db1 = sk_desc_add_bytes(db1_base, k_sub_bytes);
      const uint64_t db2 = (LVLS == 3) ? sk_desc_add_bytes(db2_base, k_sub_bytes) : 0ULL;
      const int k_abs = ((kb_beg + step) << 6) + (ks << 5);

      #pragma unroll
      for (int d = 0; d < 4; ++d) sk_fence_acc(S[d]);

      auto issue_p1 = [&]<int I>() {
        constexpr int BUF = I & 1;
        sk_load_a_limb(a_row0 + I * plane_a, a_row1 + I * plane_a, k_abs, t, rA[BUF]);
        sk_fence_rA(rA[BUF]);
        cute::warpgroup_arrive();
        sk_wgmma_64x64x32_s8s8_rs(S[I], rA[BUF], db0);
        if constexpr (I < 3) sk_wgmma_64x64x32_s8s8_rs(S[I + 1], rA[BUF], db1);
        if constexpr (LVLS == 3 && I < 2) sk_wgmma_64x64x32_s8s8_rs(S[I + 2], rA[BUF], db2);
        cute::warpgroup_commit_batch();
        if constexpr (I >= 1) {
          cute::warpgroup_wait<1>();
          sk_fence_rA(rA[BUF ^ 1]);
        }
      };
      issue_p1.template operator()<0>();
      issue_p1.template operator()<1>();
      issue_p1.template operator()<2>();
      issue_p1.template operator()<3>();
      cute::warpgroup_wait<0>();
      sk_fence_rA(rA[0]);
      sk_fence_rA(rA[1]);
      #pragma unroll
      for (int d = 0; d < 4; ++d) sk_fence_acc(S[d]);
    }
  }
  sk_cp_async_wait<0>();
  __syncthreads();

  constexpr int CTA_THR = 128 * WGS;
  #pragma unroll
  for (int r = 0; r < NREGS; ++r) {
    const u64 p1 = sk_sext64(S[0][r])
                 + (sk_sext64(S[1][r]) << 8)
                 + (sk_sext64(S[2][r]) << 16)
                 + (sk_sext64(S[3][r]) << 24);
    sAcc64[static_cast<size_t>(r) * CTA_THR + tid] = p1;
  }

  // Limb pairs whose sum is 4 to 7
  #pragma unroll
  for (int d = 0; d < 4; ++d) {
    #pragma unroll
    for (int r = 0; r < NREGS; ++r) S[d][r] = 0u;
  }
  load_sB(0, kb_beg);
  sk_cp_async_commit();
  if (1 < n_steps) load_sB(1, kb_beg + 1);
  sk_cp_async_commit();

  for (int step = 0; step < n_steps; ++step) {
    const int st = step & 3;
    sk_cp_async_wait<1>();
    __syncthreads();
    if (step + 2 < n_steps) load_sB((step + 2) & 3, kb_beg + step + 2);
    sk_cp_async_commit();

    const int8_t* sB_cur = sB_base + static_cast<size_t>(st) * STAGE_BYTES;
    const uint64_t db0_base = sk_make_desc_sw64(sB_cur);
    const uint64_t db1_base = sk_make_desc_sw64(sB_cur + LVL_BYTES);
    const uint64_t db2_base = (LVLS == 3) ? sk_make_desc_sw64(sB_cur + 2ULL * LVL_BYTES) : 0ULL;

    #pragma unroll 1
    for (int ks = 0; ks < 2; ++ks) {
      const uint32_t k_sub_bytes = static_cast<uint32_t>(ks << 5);
      const uint64_t db0 = sk_desc_add_bytes(db0_base, k_sub_bytes);
      const uint64_t db1 = sk_desc_add_bytes(db1_base, k_sub_bytes);
      const uint64_t db2 = (LVLS == 3) ? sk_desc_add_bytes(db2_base, k_sub_bytes) : 0ULL;
      const int k_abs = ((kb_beg + step) << 6) + (ks << 5);

      #pragma unroll
      for (int d = 0; d < 4; ++d) sk_fence_acc(S[d]);

      auto issue_p2 = [&]<int I, bool DO_WAIT>() {
        constexpr int BUF = I & 1;
        sk_load_a_limb(a_row0 + I * plane_a, a_row1 + I * plane_a, k_abs, t, rA[BUF]);
        sk_fence_rA(rA[BUF]);
        cute::warpgroup_arrive();
        if constexpr (I >= 4) sk_wgmma_64x64x32_s8s8_rs(S[I - 4], rA[BUF], db0);
        if constexpr (I >= 3 && I <= 6) sk_wgmma_64x64x32_s8s8_rs(S[I - 3], rA[BUF], db1);
        if constexpr (LVLS == 3 && I >= 2 && I <= 5) sk_wgmma_64x64x32_s8s8_rs(S[I - 2], rA[BUF], db2);
        cute::warpgroup_commit_batch();
        if constexpr (DO_WAIT) {
          cute::warpgroup_wait<1>();
          sk_fence_rA(rA[BUF ^ 1]);
        }
      };
      if constexpr (LVLS == 3) {
        issue_p2.template operator()<2, false>();
        issue_p2.template operator()<3, true>();
      } else {
        issue_p2.template operator()<3, false>();
      }
      issue_p2.template operator()<4, true>();
      issue_p2.template operator()<5, true>();
      issue_p2.template operator()<6, true>();
      issue_p2.template operator()<7, true>();
      cute::warpgroup_wait<0>();
      sk_fence_rA(rA[0]);
      sk_fence_rA(rA[1]);
      #pragma unroll
      for (int d = 0; d < 4; ++d) sk_fence_acc(S[d]);
    }
  }
  sk_cp_async_wait<0>();

  auto fold64 = [&](int r) -> u64 {
    return sAcc64[static_cast<size_t>(r) * CTA_THR + tid]
         + (sk_sext64(S[0][r]) << 32)
         + (sk_sext64(S[1][r]) << 40)
         + (sk_sext64(S[2][r]) << 48)
         + (sk_sext64(S[3][r]) << 56);
  };
  if (m_r0 < M) {
    u64* c_r0 = Cacc + static_cast<long long>(m_r0) * N;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int col0 = n0 + (c << 3) + (t << 1);
      if (col0 < N)     atomicAdd(c_r0 + col0,     fold64(c*4+0));
      if (col0 + 1 < N) atomicAdd(c_r0 + col0 + 1, fold64(c*4+1));
    }
  }
  if (m_r1 < M) {
    u64* c_r1 = Cacc + static_cast<long long>(m_r1) * N;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int col0 = n0 + (c << 3) + (t << 1);
      if (col0 < N)     atomicAdd(c_r1 + col0,     fold64(c*4+2));
      if (col0 + 1 < N) atomicAdd(c_r1 + col0 + 1, fold64(c*4+3));
    }
  }
}

struct WglSkFinParams {
  const int64_t* cconst;
  int64_t* C;
  const int64_t* bias;
  const int64_t* res;
  const int64_t* pre_add;
  const int64_t* cmap;
  int M, N, Mhalf, log2_div;
  int ts1_pair, a_perm, n_valid, zor;
  long long ldc;
  u64 ts1_seed;
  const long long* ts1_seed_dev;
  long long ts1_seed_off;
};

template <class RNG> struct sk_one_word_ts {
  static constexpr bool value = !mask_is_nodraw<RNG>::value;
};

template <class RNG, bool SCATTER>
__global__ void __launch_bounds__(256)
gemm_s8limb_wgmma_sk_finalize_kernel(WglSkFinParams p, u64* Cacc) {
  MaskBlock<RNG> mblk;
  const bool pair = (!mask_is_nodraw<RNG>::value) && (p.ts1_pair != 0) && (p.log2_div != 0);
  const long long stride = static_cast<long long>(p.Mhalf) * p.N;
  const long long lanes = pair ? stride : static_cast<long long>(p.M) * p.N;
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  unsigned int mw = 0u;                 // the word of this thread's pair
  bool one_word = false;
  if constexpr (sk_one_word_ts<RNG>::value) {
    one_word = pair && p.log2_div >= 1 && p.log2_div <= ts::TS1_MAX_K;
  }
  if constexpr (sk_one_word_ts<RNG>::value && !mask_is_hwfifo<RNG>::value) {
    if (one_word) {
      __shared__ unsigned int s_mw[mask_fill_words<RNG, 1, 256>::value];
      const u64 seed = p.ts1_seed_dev ? static_cast<u64>(p.ts1_seed_dev[p.ts1_seed_off]) : p.ts1_seed;
      const long long left = lanes - static_cast<long long>(blockIdx.x) * 256;
      mask_cta_fill<RNG, 1, 256>(s_mw, mblk, seed, static_cast<u64>(blockIdx.x), left < 256 ? static_cast<int>(left) : 256);
      mw = s_mw[threadIdx.x];
    }
  }
  if (idx >= lanes) return;

  const int n = static_cast<int>(idx % p.N);
  const int row = static_cast<int>(idx / p.N);
  const bool aperm = pair && (p.a_perm != 0);
  const long long src0 =
      aperm ? (static_cast<long long>((row / 8) * 16 + (row % 8)) * p.N + n) : idx;
  const long long sstep = aperm ? (8LL * p.N) : stride;
  const u64 cc = p.cconst ? static_cast<u64>(__ldg(p.cconst + n)) : 0ull;

  long long rr[2];
  const int nk = pair ? 2 : 1;
  #pragma unroll
  for (int k = 0; k < 2; ++k) {
    if (k >= nk) break;
    const long long id = src0 + static_cast<long long>(k) * sstep;
    long long r = static_cast<long long>(Cacc[id] + cc);
    if (p.zor) Cacc[id] = 0ull;
    if (p.pre_add != nullptr)
      r = static_cast<long long>(static_cast<u64>(r) +
                                 static_cast<u64>(__ldg(p.pre_add + id)));
    rr[k] = r;
  }

  if constexpr (SCATTER) {
    if (n >= p.n_valid) return;
  }

  if constexpr (!mask_is_nodraw<RNG>::value) {
    if (pair) {
      const u64 seed = p.ts1_seed_dev
          ? static_cast<u64>(p.ts1_seed_dev[p.ts1_seed_off])
          : p.ts1_seed;
      if (one_word) {
        u64 q0, q1;
        if constexpr (mask_is_hwfifo<RNG>::value) {
          RNG st;
          mask_init(&st, mblk, seed, static_cast<u64>(idx), 0);
          ts::ts1_biased_st(&st, static_cast<u64>(rr[0]), static_cast<u64>(rr[1]), p.log2_div, &q0, &q1);
        } else {
          ts::ts1_biased(mw, static_cast<u64>(rr[0]), static_cast<u64>(rr[1]), p.log2_div, &q0, &q1);
        }
        rr[0] = static_cast<long long>(q0);
        rr[1] = static_cast<long long>(q1);
      } else {
      long long q0, q1;
      ts::ts_biased_pair<RNG>(mblk, seed, static_cast<u64>(idx),
                              static_cast<u64>(rr[0]), static_cast<u64>(rr[1]),
                              p.log2_div, &q0, &q1);
      rr[0] = q0;
      rr[1] = q1;
      }
    }
  }

  if constexpr (SCATTER) {
    const long long col = static_cast<long long>(__ldg(p.cmap + n));
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
      if (k >= nk) break;
      const int rw = row + k * p.Mhalf;
      const long long oidx = static_cast<long long>(rw) * p.ldc + col;
      long long r = rr[k];
      if (p.bias != nullptr && rw < p.Mhalf)
        r = static_cast<long long>(static_cast<u64>(r) +
                                   static_cast<u64>(__ldg(p.bias + col)));
      if (p.res != nullptr)
        r = static_cast<long long>(static_cast<u64>(r) +
                                   static_cast<u64>(__ldg(p.res + oidx)));
      p.C[oidx] = r;
    }
  } else {
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
      if (k >= nk) break;
      const long long id = idx + static_cast<long long>(k) * stride;
      const bool share0 = pair ? (k == 0) : (row < p.Mhalf);
      long long r = rr[k];
      if (p.bias != nullptr && share0)
        r = static_cast<long long>(static_cast<u64>(r) +
                                   static_cast<u64>(__ldg(p.bias + n)));
      if (p.res != nullptr)
        r = static_cast<long long>(static_cast<u64>(r) +
                                   static_cast<u64>(__ldg(p.res + id)));
      p.C[id] = r;
    }
  }
}

static u64* sk_scratch(size_t elems, cudaStream_t stream) {
  static u64* ptr = nullptr;
  static size_t cap = 0;
  static std::mutex mu;
  std::lock_guard<std::mutex> lk(mu);
  if (elems > cap) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
        cap_st != cudaStreamCaptureStatusNone) {
      return nullptr;
    }
    u64* new_ptr = nullptr;
    if (cudaMalloc(&new_ptr, elems * sizeof(u64)) != cudaSuccess) {
      return nullptr;
    }
    if (ptr) cudaFree(ptr);
    ptr = new_ptr;
    cap = elems;
    cudaMemsetAsync(ptr, 0, cap * sizeof(u64), stream);
  }
  return ptr;
}

template <int LVLS, int WGS>
static bool launch_nt32(const int8_t* A, const int8_t* B, u64* Cacc,
                        int M, int K, int N, int sk, cudaStream_t stream) {
  constexpr int smem = 4 * LVLS * 32 * 128;
  static const bool ok = wgl::wg_set_smem(
      gemm_s8limb_exact_sk_wgmma_nt32_kernel<LVLS, WGS>, smem);
  if (!ok) return false;
  dim3 grid((unsigned)((M + 64 * WGS - 1) / (64 * WGS)),
            (unsigned)((N + 31) / 32), (unsigned)sk);
  gemm_s8limb_exact_sk_wgmma_nt32_kernel<LVLS, WGS>
      <<<grid, 128 * WGS, smem, stream>>>(A, B, Cacc, M, K, N, sk);
  return cudaGetLastError() == cudaSuccess;
}

template <int LVLS>
static bool launch_nt64(const int8_t* A, const int8_t* B, u64* Cacc,
                        int M, int K, int N, int sk, cudaStream_t stream) {
  constexpr int smem = 4 * LVLS * 64 * 64 + 128 * 32 * 8;
  static const bool ok = wgl::wg_set_smem(
      gemm_s8limb_exact_sk_wgmma_nt64_kernel<LVLS, 1>, smem);
  if (!ok) return false;
  dim3 grid((unsigned)((M + 63) / 64),
            (unsigned)((N + 63) / 64), (unsigned)sk);
  gemm_s8limb_exact_sk_wgmma_nt64_kernel<LVLS, 1>
      <<<grid, 128, smem, stream>>>(A, B, Cacc, M, K, N, sk);
  return cudaGetLastError() == cudaSuccess;
}

template <class RNG, bool SCATTER>
static void launch_fin_typed(const WglSkFinParams& fp, u64* Cacc,
                             int fblocks, cudaStream_t stream) {
  constexpr int smem = mask_smem<RNG>::words * (int)sizeof(unsigned int);
  gemm_s8limb_wgmma_sk_finalize_kernel<RNG, SCATTER>
      <<<fblocks, 256, smem, stream>>>(fp, Cacc);
}

static void launch_fin(const WglSkFinParams& fp, u64* Cacc, bool scatter,
                       cudaStream_t stream) {
  const size_t felems = static_cast<size_t>(fp.Mhalf) * static_cast<size_t>(fp.N);
  const int fblocks = static_cast<int>((felems + 255ULL) / 256ULL);
  if (fblocks <= 0) return;

  if (scatter) {
    MASKEDML_MASK_DISPATCH((launch_fin_typed<RNGSEL, true>(fp, Cacc, fblocks, stream)));
  } else {
    MASKEDML_MASK_DISPATCH((launch_fin_typed<RNGSEL, false>(fp, Cacc, fblocks, stream)));
  }
}

}  // namespace wgl_sk

bool gemm_s8limb_exact_sk_wgmma_launch(
    const int8_t *A, const int8_t *B, const int64_t *cconst, int64_t *C,
    const int64_t *bias, const int64_t *res,
    int M, int K, int N, int NL, int lvls, int log2_div, int Mhalf,
    unsigned long long ts1_seed,
    const long long *ts1_seed_dev, long long ts1_seed_off,
    const int64_t *cmap, int n_valid, long long ldc,
    cudaStream_t stream) {
  if (NL != WGL_NL || (lvls != 2 && lvls != 3)) return false;
  if (M <= 0 || K <= 0 || N <= 0) return false;
  if ((K % 64) != 0) return false;
  if ((((uintptr_t)A) & 15) != 0 || (((uintptr_t)B) & 15) != 0) return false;
  if (log2_div < 1 || log2_div > 62) return false;
  if (Mhalf <= 0 || Mhalf * 2 != M) return false;
  if (cmap != nullptr && (n_valid <= 0 || n_valid > N || ldc <= 0)) return false;

  int nt = (N <= 48 || M <= 16 || (N <= 64 && M < 128)) ? 32 : 64;
  if (nt == 32 && (K % 128) != 0) nt = 64;

  // One or two warpgroups
  const int n_tiles = (N + nt - 1) / nt;
  const int m_tiles_2wg = (M + 127) / 128;
  const int wgs = (M >= 128 && m_tiles_2wg * n_tiles >= 64) ? 2 : 1;
  if (wgs == 2 && (nt == 64 || lvls == 2)) return false;

  const int blk_k = (nt == 32) ? 128 : 64;
  const int k_blks = K / blk_k;
  if (k_blks <= 0) return false;

  int sk = 1;
  const int mt = (M + 64 * wgs - 1) / (64 * wgs);
  const int base_ctas = mt * n_tiles;
  const int target_ctas = (wgs == 1 && nt == 32) ? 396 : 264;
  if (base_ctas < target_ctas) {
    int want = (target_ctas + base_ctas - 1) / base_ctas;
    if (want > 32) want = 32;
    int p2 = 1;
    while (p2 < want) p2 <<= 1;
    sk = p2;
  }
  while (sk > 1 && (k_blks / sk) < 4) sk >>= 1;
  if (sk > k_blks) sk = k_blks;

  const int blks_per_sp = (k_blks + sk - 1) / sk;
  const int k_slice = blks_per_sp * blk_k;
  if ((double)lvls * (double)k_slice * 16384.0 >= 2147483648.0) return false;

  const size_t elems = static_cast<size_t>(M) * static_cast<size_t>(N);
  wgl_sk::u64* Cacc = wgl_sk::sk_scratch(elems, stream);
  if (Cacc == nullptr) return false;

  bool ok = false;
  if (lvls == 2)
    ok = (nt == 32) ? wgl_sk::launch_nt32<2, 1>(A, B, Cacc, M, K, N, sk, stream)
                    : wgl_sk::launch_nt64<2>(A, B, Cacc, M, K, N, sk, stream);
  else if (nt == 32)
    ok = (wgs == 2) ? wgl_sk::launch_nt32<3, 2>(A, B, Cacc, M, K, N, sk, stream)
                    : wgl_sk::launch_nt32<3, 1>(A, B, Cacc, M, K, N, sk, stream);
  else
    ok = wgl_sk::launch_nt64<3>(A, B, Cacc, M, K, N, sk, stream);
  if (!ok) {
    cudaMemsetAsync(Cacc, 0, elems * sizeof(wgl_sk::u64), stream);
    return false;
  }

  wgl_sk::WglSkFinParams fp{};
  fp.cconst = cconst;
  fp.C = C;
  fp.bias = bias;
  fp.res = res;
  fp.pre_add = nullptr;
  fp.cmap = cmap;
  fp.M = M;
  fp.N = N;
  fp.Mhalf = Mhalf;
  fp.log2_div = log2_div;
  fp.ts1_pair = 1;
  fp.a_perm = 0;
  fp.n_valid = (cmap != nullptr) ? n_valid : N;
  fp.zor = 1;
  fp.ldc = (cmap != nullptr) ? ldc : static_cast<long long>(N);
  fp.ts1_seed = ts1_seed;
  fp.ts1_seed_dev = ts1_seed_dev;
  fp.ts1_seed_off = ts1_seed_off;

  wgl_sk::launch_fin(fp, Cacc, cmap != nullptr, stream);
  return cudaGetLastError() == cudaSuccess;
}

void gemm_s8limb_wgmma_sk_set_root(const unsigned int* rk) {
  MASKEDML_AES_ROOT_INSTALL(rk);
}
