// Lower triangle of QK^T of the LLM prefill (H100)
#include <cuda_runtime.h>

#include <c10/cuda/CUDAStream.h>

#ifndef CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
#define CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
#endif
#include <cute/tensor.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>

#include <cutlass/arch/reg_reconfig.h>

#include "bmm_tc_kernels.cuh"
#include "mask_stream.cuh"
#include "aes_root.cuh"

template <class RNG>
static constexpr int wg_mask_bytes() {
  return mask_smem<RNG>::words * (int)sizeof(unsigned int);
}
#include "wgmma_limb_common.cuh"
#include "llm_sw_common.cuh"

using namespace cute;

static __device__ __forceinline__ u64 wg_opaque_add(u64 a, u64 b) {
  u64 r; asm("add.u64 %0, %1, %2;" : "=l"(r) : "l"(a), "l"(b)); return r;
}
// Subtraction that the compiler does not reorder
static __device__ __forceinline__ u64 wg_pin_sub_u64(u64 a, u64 b) {
  u64 r; asm volatile("sub.u64 %0, %1, %2;" : "=l"(r) : "l"(a), "l"(b)); return r;
}

template <class RNG>
static __device__ __forceinline__ void wg_packed_draw8(
    const MaskBlock<RNG>& mblk, u64 seed, u64 blk8_key, u64 out[8]) {
  constexpr int W = mask_block_words<RNG>::value;
  constexpr int W2 = (W >= 2) ? (W / 2) : 1;
  static_assert(8 % W2 == 0, "wg_packed_draw8 requires W2 to divide 8");
  constexpr int SUB = 8 / W2;
#pragma unroll
  for (int b = 0; b < SUB; ++b) {
    RNG st;
    mask_init(&st, mblk, seed, blk8_key * (u64)SUB + (u64)b, 0);
#pragma unroll
    for (int u = 0; u < W2; ++u) {
      const u64 hi = (u64)curand(&st);
      const u64 lo = (u64)curand(&st);
      out[b * W2 + u] = (hi << 32) | lo;
    }
  }
}

template <class RNG>
static __device__ __forceinline__ void wg_packed_draw4(
    const MaskBlock<RNG>& mblk, u64 seed, u64 blk4_key, u64 out[4]) {
  constexpr int W = mask_block_words<RNG>::value;
  constexpr int W2 = (W >= 2) ? (W / 2) : 1;
  if constexpr (W2 >= 4) {
    RNG st;
    mask_init(&st, mblk, seed, blk4_key, 0);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const u64 hi = (u64)curand(&st);
      const u64 lo = (u64)curand(&st);
      out[u] = (hi << 32) | lo;
    }
  } else {
    static_assert(4 % W2 == 0, "wg_packed_draw4 requires W2 to divide 4");
    constexpr int SUB = 4 / W2;
#pragma unroll
    for (int b = 0; b < SUB; ++b) {
      RNG st;
      mask_init(&st, mblk, seed, blk4_key * (u64)SUB + (u64)b, 0);
#pragma unroll
      for (int u = 0; u < W2; ++u) {
        const u64 hi = (u64)curand(&st);
        const u64 lo = (u64)curand(&st);
        out[b * W2 + u] = (hi << 32) | lo;
      }
    }
  }
}

static __device__ __forceinline__ u64 wg_packed_s_blk8_key(
    long long fbase, int rowA, int nA, int N) {
  return (u64)(fbase >> 3)
       + (u64)rowA * (u64)(N >> 3)
       + (u64)((nA >> 5) << 2)
       + (u64)((nA & 7) >> 1);
}

template <class RNG>
static __device__ __forceinline__ u64 wg_packed_s_blk8_key_rng(
    long long fbase, int rowA, int nA, int N) {
  if constexpr (mask_philox_stream<RNG>::value) {
    const u64 col_part = (u64)(((nA >> 5) << 2) | ((nA & 7) >> 1));
    return ((u64)(fbase >> 3) + (u64)rowA * (u64)(N >> 3)) + col_part;
  } else {
    return wg_packed_s_blk8_key(fbase, rowA, nA, N);
  }
}

static __device__ __forceinline__ void wg_qk_unpack_lo2(
    uint4 qa, uint4 qb, llmsw::u32& l0, llmsw::u32& l1) {
  const llmsw::u32 p01 = __byte_perm(qa.x, qa.z, 0x5140);
  const llmsw::u32 p23 = __byte_perm(qb.x, qb.z, 0x5140);
  l0 = __byte_perm(p01, p23, 0x5410);
  l1 = __byte_perm(p01, p23, 0x7632);
}
static __device__ __forceinline__ void wg_qk_unpack_mid2(
    uint4 qa, uint4 qb, llmsw::u32& l2, llmsw::u32& l3) {
  const llmsw::u32 p01 = __byte_perm(qa.x, qa.z, 0x7362);
  const llmsw::u32 p23 = __byte_perm(qb.x, qb.z, 0x7362);
  l2 = __byte_perm(p01, p23, 0x5410);
  l3 = __byte_perm(p01, p23, 0x7632);
}
static __device__ __forceinline__ void wg_qk_unpack_hi2a(
    uint4 qa, uint4 qb, llmsw::u32& l4, llmsw::u32& l5) {
  const llmsw::u32 p01 = __byte_perm(qa.y, qa.w, 0x5140);
  const llmsw::u32 p23 = __byte_perm(qb.y, qb.w, 0x5140);
  l4 = __byte_perm(p01, p23, 0x5410);
  l5 = __byte_perm(p01, p23, 0x7632);
}
static __device__ __forceinline__ void wg_qk_unpack_hi2b(
    uint4 qa, uint4 qb, llmsw::u32& l6, llmsw::u32& l7) {
  const llmsw::u32 p01 = __byte_perm(qa.y, qa.w, 0x7362);
  const llmsw::u32 p23 = __byte_perm(qb.y, qb.w, 0x7362);
  l6 = __byte_perm(p01, p23, 0x5410);
  l7 = __byte_perm(p01, p23, 0x7632);
}

template <class RNG>
static __global__ void __launch_bounds__(256)
pb_prep_b_qk_rs_sw32_kernel(
    const int64_t* __restrict__ k0,
    const int64_t* __restrict__ k1,
    int8_t* __restrict__ kp0_pack,
    int8_t* __restrict__ kp1_pack,
    long long groups, int N, int K,
    u64 seed_r_, const int64_t* __restrict__ seedp, int seed_idx) {
  MaskBlock<RNG> mblk;
  const u64 seed_r = seedp ? (u64)seedp[seed_idx] : seed_r_;
  __shared__ alignas(16) int8_t sP0[8192];
  __shared__ alignas(16) int8_t sP1[8192];
  const int n_tiles = N >> 5;
  const int k_tiles = K >> 5;
  const long long tiles_per_grp = (long long)n_tiles * (long long)k_tiles;
  const long long total_tiles = groups * tiles_per_grp;
  const int tid = (int)threadIdx.x;
  const int nl0 = tid >> 4;
  const int kl_pair = (tid & 15) << 1;

  for (long long tile = (long long)blockIdx.x; tile < total_tiles;
       tile += (long long)gridDim.x) {
    const long long grp = tile / tiles_per_grp;
    const int rem = (int)(tile - grp * tiles_per_grp);
    const int nt = rem / k_tiles;
    const int kt = rem - nt * k_tiles;
    const int k_base = (kt << 5) + kl_pair;

    u64 r_buf[4];
    wg_packed_draw4<RNG>(mblk, seed_r, (u64)tile * 256ULL + (u64)tid, r_buf);

#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int nl = nl0 + (p << 4);
      const int n = (nt << 5) + nl;
      const long long idx0 = (grp * (long long)N + n) * (long long)K + k_base;
      const ulonglong2 q0 = *reinterpret_cast<const ulonglong2*>(k0 + idx0);
      const u64 u0_arr[2] = {q0.x, q0.y};
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kl = kl_pair + e;
        const u64 y0 = llmsw::opaque_add_u64(u0_arr[e], r_buf[(p << 1) + e]);
        int8_t b0[8];
        llmsw::decompose_balanced_s8<8>((int64_t)y0, b0);
        const int off = llmsw::swiz32_byte_off(nl, kl);
#pragma unroll
        for (int j = 0; j < 8; ++j) sP0[(j << 10) + off] = b0[j];
      }
      const ulonglong2 q1 = *reinterpret_cast<const ulonglong2*>(k1 + idx0);
      const u64 u1_arr[2] = {q1.x, q1.y};
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kl = kl_pair + e;
        const u64 y1 = llmsw::opaque_sub_u64(u1_arr[e], r_buf[(p << 1) + e]);
        int8_t b1[8];
        llmsw::decompose_balanced_s8<8>((int64_t)y1, b1);
        const int off = llmsw::swiz32_byte_off(nl, kl);
#pragma unroll
        for (int j = 0; j < 8; ++j) sP1[(j << 10) + off] = b1[j];
      }
    }
    __syncthreads();

    const size_t base = (size_t)tile * 8192ULL;
    const uint4* src0 = reinterpret_cast<const uint4*>(sP0);
    const uint4* src1 = reinterpret_cast<const uint4*>(sP1);
    uint4* dst0 = reinterpret_cast<uint4*>(kp0_pack + base);
    uint4* dst1 = reinterpret_cast<uint4*>(kp1_pack + base);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int idx16 = tid + (q << 8);
      dst0[idx16] = src0[idx16];
      dst1[idx16] = src1[idx16];
    }
    __syncthreads();
  }
}

template <bool IS_Z1, class RNG>
static __global__ void __launch_bounds__(128, 1)
wgmma_tc_qk_causal3_rs_nt32_kernel(
    const int64_t* __restrict__ Q0,
    const int64_t* __restrict__ Q1,
    const int8_t* __restrict__ Kp0_pack,
    const int8_t* __restrict__ Kp1_pack,
    int64_t* __restrict__ out_z,
    const int64_t* __restrict__ starts,
    const int64_t* __restrict__ sentp,
    int M, int N, int K,
    int G, int Gk, int yrep,
    u64 fseed_, const int64_t* __restrict__ seedp, int seed_idx) {
  constexpr int NT = 32;
  constexpr int TM = 64;
  constexpr int NREGS = 16;
  constexpr int STAGES = 3;
  constexpr size_t SB_STAGE_BYTES = 8192ULL;
  constexpr uint32_t J_STRIDE_BYTES = 1024u;

  const int tid = (int)threadIdx.x;
  const int cta_n = (int)blockIdx.x;
  const int cta_m = (int)blockIdx.y;
  const long long bi = (long long)blockIdx.z;
  const long long past = (long long)(N - M);
  const long long fbase = bi * (long long)M * (long long)N;
  const long long N2 = (long long)(N >> 1);

  bool dead = ((long long)cta_n * NT >= past + (long long)(cta_m + 1) * TM);
  long long start_bi = 0;
  if (starts != nullptr) {
    start_bi = starts[bi];
    if (start_bi < 0) start_bi = 0;
    if (!dead) {
      const long long bmin = past + (long long)cta_m * TM;
      const long long lo_tile = (start_bi > bmin) ? bmin : start_bi;
      dead = ((long long)(cta_n + 1) * NT <= lo_tile);
    }
  }
  if (dead) {
    const u64 zv = (u64)(IS_Z1 ? (sentp ? sentp[0] : 0LL) : 0LL);
    const ulonglong2 zvec = make_ulonglong2(zv, zv);
    ulonglong2* zt2 = reinterpret_cast<ulonglong2*>(
        out_z + fbase + (long long)(cta_m * TM) * N + (long long)cta_n * NT);
    constexpr int nn2 = NT / 2;
    for (int e = tid; e < TM * nn2; e += 128) {
      const int r = e / nn2, c2 = e - r * nn2;
      zt2[(long long)r * N2 + c2] = zvec;
    }
    return;
  }

  MaskBlock<RNG> mblk;
  const u64 fseed = seedp ? (u64)seedp[seed_idx] : fseed_;

  extern __shared__ __align__(1024) int8_t smem_raw[];
  constexpr size_t kMaskBytes =
      ((size_t)wg_mask_bytes<RNG>() + 1023u) & ~1023u;
  int8_t* sB_base = smem_raw + kMaskBytes;

  const long long hh = bi / G;
  const long long gg = bi - hh * G;
  const long long bj = hh * Gk + (int)gg / yrep;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int t    = lane & 3;

  const int m_r0 = cta_m * TM + (warp << 4) + g;
  const int m_r1 = m_r0 + 8;
  const int n0   = cta_n * NT;
  const int n_tiles = N >> 5;
  const int k_tiles = K >> 5;
  const int n_steps = IS_Z1 ? (3 * k_tiles) : k_tiles;

  const size_t q_row0_off = (size_t)bi * M * K + (size_t)m_r0 * K;
  const size_t q_row_stride = (size_t)8 * K;
  const size_t kp_grp_off = (size_t)bj * n_tiles * k_tiles * 8192ULL;

  auto load_sB_pk = [&](int st_idx, int p, int kt) {
    const int8_t* Kp_cur =
        (IS_Z1 ? ((p == 1) ? Kp0_pack : Kp1_pack) : Kp0_pack) + kp_grp_off;
    const int8_t* src_brick =
        Kp_cur + ((size_t)cta_n * k_tiles + kt) * 8192ULL;
    int8_t* dst = sB_base + (size_t)st_idx * SB_STAGE_BYTES;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int v = tid + (q << 7);
      llmsw::cp_async_16b_uncond(dst + (v << 4), src_brick + (v << 4));
    }
  };

  auto adv_pk = [&](int& p, int& kt) {
    if (++kt == k_tiles) { kt = 0; ++p; }
  };

  int ld_p = 0, ld_kt = 0;
  load_sB_pk(0, ld_p, ld_kt);
  llmsw::cp_async_commit();
  adv_pk(ld_p, ld_kt);
  if (1 < n_steps) {
    load_sB_pk(1, ld_p, ld_kt);
    adv_pk(ld_p, ld_kt);
  }
  llmsw::cp_async_commit();

  llmsw::PrefetchA pf;
  {
    const int64_t* r0p = Q0 + q_row0_off;
    llmsw::load_prefetch_a(pf, r0p, r0p + q_row_stride, 0, t);
  }

  u64 acc64[NREGS];
  if constexpr (IS_Z1) {
    const int nA0 = n0 + (t << 1);
    {
      u64 s0[8];
      wg_packed_draw8<RNG>(mblk, fseed, wg_packed_s_blk8_key_rng<RNG>(fbase, m_r0, nA0, N), s0);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        acc64[c * 4 + 0] = wg_pin_sub_u64(0ull, s0[2 * c + 0]);
        acc64[c * 4 + 1] = wg_pin_sub_u64(0ull, s0[2 * c + 1]);
      }
    }
    {
      u64 s1[8];
      wg_packed_draw8<RNG>(mblk, fseed, wg_packed_s_blk8_key_rng<RNG>(fbase, m_r1, nA0, N), s1);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        acc64[c * 4 + 2] = wg_pin_sub_u64(0ull, s1[2 * c + 0]);
        acc64[c * 4 + 3] = wg_pin_sub_u64(0ull, s1[2 * c + 1]);
      }
    }
  } else {
#pragma unroll
    for (int r = 0; r < NREGS; ++r) acc64[r] = 0ull;
  }

  llmsw::u32 S[8][NREGS];
  llmsw::u32 rA_h[4][4];
  int step = 0, cur_st = 0, prev_st = 2;
  int pf_p = 0, pf_kt = 0;
  adv_pk(pf_p, pf_kt);

  constexpr int NP = IS_Z1 ? 3 : 1;
#pragma unroll 1
  for (int p = 0; p < NP; ++p) {
#pragma unroll
    for (int d = 0; d < 8; ++d) {
#pragma unroll
      for (int r = 0; r < NREGS; ++r) S[d][r] = 0u;
    }
    for (int kt = 0; kt < k_tiles; ++kt, ++step) {
      llmsw::cp_async_wait<1>();
      __syncthreads();
      const int8_t* sB_cur = sB_base + (size_t)cur_st * SB_STAGE_BYTES;
      const uint64_t db0 = llmsw::make_desc_sw32(sB_cur);

      wg_qk_unpack_lo2(pf.r0k0_a, pf.r0k0_b, rA_h[0][0], rA_h[1][0]);
      wg_qk_unpack_lo2(pf.r1k0_a, pf.r1k0_b, rA_h[0][1], rA_h[1][1]);
      wg_qk_unpack_lo2(pf.r0k1_a, pf.r0k1_b, rA_h[0][2], rA_h[1][2]);
      wg_qk_unpack_lo2(pf.r1k1_a, pf.r1k1_b, rA_h[0][3], rA_h[1][3]);
      wg_qk_unpack_mid2(pf.r0k0_a, pf.r0k0_b, rA_h[2][0], rA_h[3][0]);
      wg_qk_unpack_mid2(pf.r1k0_a, pf.r1k0_b, rA_h[2][1], rA_h[3][1]);
      wg_qk_unpack_mid2(pf.r0k1_a, pf.r0k1_b, rA_h[2][2], rA_h[3][2]);
      wg_qk_unpack_mid2(pf.r1k1_a, pf.r1k1_b, rA_h[2][3], rA_h[3][3]);
#pragma unroll
      for (int i = 0; i < 4; ++i) llmsw::fence_rA(rA_h[i]);
#pragma unroll
      for (int d = 0; d < 8; ++d) llmsw::fence_regs(S[d]);
      llmsw::wg_arrive();
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint64_t db = llmsw::desc_add_bytes(db0, (uint32_t)j * J_STRIDE_BYTES);
        const int imax = (8 - j < 4) ? (8 - j) : 4;
#pragma unroll
        for (int i = 0; i < imax; ++i) {
          llmsw::wgmma_64x32x32_u8s8_rs(S[i + j], rA_h[i], db, llmsw::ScaleOut::One);
        }
      }
      llmsw::wg_commit();
      llmsw::wg_wait<0>();

      if (step + 2 < n_steps) {
        load_sB_pk(prev_st, ld_p, ld_kt);
        adv_pk(ld_p, ld_kt);
      }
      llmsw::cp_async_commit();

      wg_qk_unpack_hi2a(pf.r0k0_a, pf.r0k0_b, rA_h[0][0], rA_h[1][0]);
      wg_qk_unpack_hi2a(pf.r1k0_a, pf.r1k0_b, rA_h[0][1], rA_h[1][1]);
      wg_qk_unpack_hi2a(pf.r0k1_a, pf.r0k1_b, rA_h[0][2], rA_h[1][2]);
      wg_qk_unpack_hi2a(pf.r1k1_a, pf.r1k1_b, rA_h[0][3], rA_h[1][3]);
      wg_qk_unpack_hi2b(pf.r0k0_a, pf.r0k0_b, rA_h[2][0], rA_h[3][0]);
      wg_qk_unpack_hi2b(pf.r1k0_a, pf.r1k0_b, rA_h[2][1], rA_h[3][1]);
      wg_qk_unpack_hi2b(pf.r0k1_a, pf.r0k1_b, rA_h[2][2], rA_h[3][2]);
      wg_qk_unpack_hi2b(pf.r1k1_a, pf.r1k1_b, rA_h[2][3], rA_h[3][3]);
#pragma unroll
      for (int i = 0; i < 4; ++i) llmsw::fence_rA(rA_h[i]);
      llmsw::wg_arrive();
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint64_t db = llmsw::desc_add_bytes(db0, (uint32_t)j * J_STRIDE_BYTES);
#pragma unroll
        for (int h = 0; h < 4 - j; ++h) {
          llmsw::wgmma_64x32x32_u8s8_rs(S[4 + h + j], rA_h[h], db, llmsw::ScaleOut::One);
        }
      }
      llmsw::wg_commit();

      if (step + 1 < n_steps) {
        const int64_t* nr0 = ((IS_Z1 && pf_p >= 1) ? Q1 : Q0) + q_row0_off;
        llmsw::load_prefetch_a(pf, nr0, nr0 + q_row_stride, pf_kt << 5, t);
        adv_pk(pf_p, pf_kt);
      }
      llmsw::wg_wait<0>();
#pragma unroll
      for (int d = 0; d < 8; ++d) llmsw::fence_regs(S[d]);

      prev_st = cur_st;
      if (++cur_st == STAGES) cur_st = 0;
    }
#pragma unroll
    for (int r = 0; r < NREGS; ++r) {
      const u64 prod_r = llmsw::horner_s32_to_u64(
          S[0][r], S[1][r], S[2][r], S[3][r],
          S[4][r], S[5][r], S[6][r], S[7][r]);
      if constexpr (IS_Z1) {
        acc64[r] = wg_opaque_add(acc64[r], prod_r);
      } else {
        acc64[r] = prod_r;
      }
    }
  }
  llmsw::cp_async_wait<0>();

  const u64 sent_u64 = (u64)(IS_Z1 ? (sentp ? sentp[0] : 0LL) : 0LL);
  const long long diag_r0 = past + m_r0;
  const long long diag_r1 = past + m_r1;
  const long long lo_r0 = (starts != nullptr) ? ((start_bi > diag_r0) ? diag_r0 : start_bi) : 0LL;
  const long long lo_r1 = (starts != nullptr) ? ((start_bi > diag_r1) ? diag_r1 : start_bi) : 0LL;
  const bool tile_all_live =
      ((long long)(n0 + NT - 1) <= past + (long long)(cta_m * TM)) &&
      (starts == nullptr || start_bi <= (long long)n0);
  ulonglong2* const out_r0_2 =
      reinterpret_cast<ulonglong2*>(out_z + fbase + (long long)m_r0 * N);
  ulonglong2* const out_r1_2 =
      reinterpret_cast<ulonglong2*>(out_z + fbase + (long long)m_r1 * N);

  const int nA = n0 + (t << 1);
  const bool r0_dead = !tile_all_live &&
      ((long long)nA > diag_r0 || (starts != nullptr && (long long)(nA + 25) < lo_r0));
  const bool r1_dead = !tile_all_live &&
      ((long long)nA > diag_r1 || (starts != nullptr && (long long)(nA + 25) < lo_r1));

  if (r0_dead && r1_dead) {
    const ulonglong2 svec = make_ulonglong2(sent_u64, sent_u64);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int col2 = (n0 + (c << 3) + (t << 1)) >> 1;
      out_r0_2[col2] = svec;
      out_r1_2[col2] = svec;
    }
    return;
  }

  if (r0_dead) {
    const ulonglong2 svec = make_ulonglong2(sent_u64, sent_u64);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      out_r0_2[(n0 + (c << 3) + (t << 1)) >> 1] = svec;
    }
  } else {
    u64 s0[8];
    if constexpr (!IS_Z1)
      wg_packed_draw8<RNG>(mblk, fseed, wg_packed_s_blk8_key_rng<RNG>(fbase, m_r0, nA, N), s0);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int col0 = n0 + (c << 3) + (t << 1);
      const int col1 = col0 + 1;
      u64 v0a = acc64[c * 4 + 0];
      u64 v0b = acc64[c * 4 + 1];
      if constexpr (!IS_Z1) {
        v0a = wg_opaque_add(v0a, s0[2 * c + 0]);
        v0b = wg_opaque_add(v0b, s0[2 * c + 1]);
      }
      if (!tile_all_live) {
        v0a = (col0 > diag_r0 || col0 < lo_r0) ? sent_u64 : v0a;
        v0b = (col1 > diag_r0 || col1 < lo_r0) ? sent_u64 : v0b;
      }
      out_r0_2[col0 >> 1] = make_ulonglong2(v0a, v0b);
    }
  }

  if (r1_dead) {
    const ulonglong2 svec = make_ulonglong2(sent_u64, sent_u64);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      out_r1_2[(n0 + (c << 3) + (t << 1)) >> 1] = svec;
    }
  } else {
    u64 s1[8];
    if constexpr (!IS_Z1)
      wg_packed_draw8<RNG>(mblk, fseed, wg_packed_s_blk8_key_rng<RNG>(fbase, m_r1, nA, N), s1);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int col0 = n0 + (c << 3) + (t << 1);
      const int col1 = col0 + 1;
      u64 v1a = acc64[c * 4 + 2];
      u64 v1b = acc64[c * 4 + 3];
      if constexpr (!IS_Z1) {
        v1a = wg_opaque_add(v1a, s1[2 * c + 0]);
        v1b = wg_opaque_add(v1b, s1[2 * c + 1]);
      }
      if (!tile_all_live) {
        v1a = (col0 > diag_r1 || col0 < lo_r1) ? sent_u64 : v1a;
        v1b = (col1 > diag_r1 || col1 < lo_r1) ? sent_u64 : v1b;
      }
      out_r1_2[col0 >> 1] = make_ulonglong2(v1a, v1b);
    }
  }
}

template <class RNG>
static void wg_launch_qk_causal3_rs_nt32(
    const int64_t* x, const int64_t* y, int8_t* bL0, int8_t* bL1,
    int64_t* z, long long entries, long long groups, long long nx, long long ny,
    long long nz, int G, int Gk, int M, int K, int N, int yrep,
    u64 seed_r, u64 seed_s, const int64_t* seedp, int seed_idx,
    const int64_t* starts, const int64_t* sentp, cudaStream_t stream) {
  const long long total_tiles = groups * (long long)(N >> 5) * (long long)(K >> 5);
  const unsigned pblocks = (unsigned)((total_tiles < 65535LL) ? total_tiles : 65535LL);
  pb_prep_b_qk_rs_sw32_kernel<RNG>
      <<<pblocks, 256, mask_smem<RNG>::words * sizeof(unsigned int), stream>>>(
          y, y + ny, bL0, bL1, groups, N, K, seed_r, seedp, seed_idx);
  constexpr size_t mask_bytes =
      ((size_t)wg_mask_bytes<RNG>() + 1023u) & ~1023u;
  constexpr size_t smem_bytes = mask_bytes + 3u * 8192u;
  dim3 grid((unsigned)(N >> 5), (unsigned)(M >> 6), (unsigned)entries);
  wgmma_tc_qk_causal3_rs_nt32_kernel<true, RNG>
      <<<grid, 128, smem_bytes, stream>>>(
          x, x + nx, bL0, bL1, z + nz, starts, sentp, M, N, K,
          G, Gk, yrep, seed_s, seedp, seed_idx + 1);
  wgmma_tc_qk_causal3_rs_nt32_kernel<false, RNG>
      <<<grid, 128, smem_bytes, stream>>>(
          x, x + nx, bL0, bL1, z, starts, sentp, M, N, K,
          G, Gk, yrep, seed_s, seedp, seed_idx + 1);
}

bool bmm_tc_wgmma_packed_qk_hpc_raw_pipeline(
    const int64_t* x, const int64_t* y, int8_t* dBL, int64_t* z,
    long long h, long long G, long long Gk,
    long long M, long long K, long long N, int yrep,
    unsigned long long seed_r, unsigned long long seed_s,
    const int64_t* seedp, int seed_idx,
    const int64_t* starts, const int64_t* sentp) {
  const long long entries = h * G;
  const long long groups = h * Gk;
  const long long nx = entries * M * K;
  const long long ny = groups * N * K;
  const long long nz = entries * M * N;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

  int8_t* bL0 = dBL;
  int8_t* bL1 = dBL + groups * N * (long long)(8 * K);

  MASKEDML_MASK_DISPATCH(wg_launch_qk_causal3_rs_nt32<RNGSEL>(
      x, y, bL0, bL1, z, entries, groups, nx, ny, nz,
      (int)G, (int)Gk, (int)M, (int)K, (int)N, yrep,
      (u64)seed_r, (u64)seed_s, seedp, seed_idx, starts, sentp, stream));
  return true;
}

void bmm_tc_wgmma_packed_qk3_set_root(const unsigned int* rk) {
  MASKEDML_AES_ROOT_INSTALL(rk);
}
