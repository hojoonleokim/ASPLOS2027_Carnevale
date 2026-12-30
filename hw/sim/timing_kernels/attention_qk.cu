// Attention product QK^T of the LLM prefill (lower triangle): software kernel and kernel with 64-bit limb accumulation. Both take 32 x 32 tiles of 8 signed limbs of K^T
#include "bmm_tc_kernels.cuh"
#include "aes_root.cuh"
#include "llm_sw_common.cuh"
#include "limb_accumulation.cuh"

MASKEDML_AES_ROOT_DEFINE

namespace limb {
using namespace llmsw;

// Sums and differences that the compiler does not take apart; pin_sub_u64 also stays at its place
__device__ __forceinline__ u64 add_u64(u64 a, u64 b) { u64 r; asm("add.u64 %0, %1, %2;" : "=l"(r) : "l"(a), "l"(b)); return r; }
__device__ __forceinline__ u64 sub_u64(u64 a, u64 b) { u64 r; asm("sub.u64 %0, %1, %2;" : "=l"(r) : "l"(a), "l"(b)); return r; }
__device__ __forceinline__ u64 pin_sub_u64(u64 a, u64 b) { u64 r; asm volatile("sub.u64 %0, %1, %2;" : "=l"(r) : "l"(a), "l"(b)); return r; }

// Eight masks from one or two blocks of random words
__device__ __forceinline__ void draw8(const MaskBlock<PhiloxStream>& block, u64 seed, u64 group, u64 out[8]) {
  #pragma unroll
  for (int b = 0; b < 4; ++b) {
    PhiloxStream st;
    mask_init(&st, block, seed, group * 4 + b, 0);
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const u64 hi = curand(&st);
      const u64 lo = curand(&st);
      out[b * 2 + u] = (hi << 32) | lo;
    }
  }
}
__device__ __forceinline__ void draw4(const MaskBlock<PhiloxStream>& block, u64 seed, u64 group, u64 out[4]) {
  #pragma unroll
  for (int b = 0; b < 2; ++b) {
    PhiloxStream st;
    mask_init(&st, block, seed, group * 2 + b, 0);
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const u64 hi = curand(&st);
      const u64 lo = curand(&st);
      out[b * 2 + u] = (hi << 32) | lo;
    }
  }
}
// One mask for the sums of a tile
__device__ __forceinline__ u64 tile_mask(const MaskBlock<PhiloxStream>& block, u64 seed, long long fbase, int row, int col, int N) {
  return pb_philox64<PhiloxStream>(block, seed, 0x8000000000000000ull + (u64)(fbase + (long long)row * N + col));
}
__device__ __forceinline__ u64 mask_group(long long fbase, int row, int col, int N) {
  return static_cast<u64>(fbase >> 3) + static_cast<u64>(row) * static_cast<u64>(N >> 3) + static_cast<u64>((col >> 5) << 2) + static_cast<u64>((col & 7) >> 1);
}
__device__ __forceinline__ void unpack_lo2(uint4 qa, uint4 qb, u32& l0, u32& l1) {
  const u32 p01 = __byte_perm(qa.x, qa.z, 0x5140);
  const u32 p23 = __byte_perm(qb.x, qb.z, 0x5140);
  l0 = __byte_perm(p01, p23, 0x5410);
  l1 = __byte_perm(p01, p23, 0x7632);
}
__device__ __forceinline__ void unpack_mid2(uint4 qa, uint4 qb, u32& l2, u32& l3) {
  const u32 p01 = __byte_perm(qa.x, qa.z, 0x7362);
  const u32 p23 = __byte_perm(qb.x, qb.z, 0x7362);
  l2 = __byte_perm(p01, p23, 0x5410);
  l3 = __byte_perm(p01, p23, 0x7632);
}
__device__ __forceinline__ void unpack_hi2a(uint4 qa, uint4 qb, u32& l4, u32& l5) {
  const u32 p01 = __byte_perm(qa.y, qa.w, 0x5140);
  const u32 p23 = __byte_perm(qb.y, qb.w, 0x5140);
  l4 = __byte_perm(p01, p23, 0x5410);
  l5 = __byte_perm(p01, p23, 0x7632);
}
__device__ __forceinline__ void unpack_hi2b(uint4 qa, uint4 qb, u32& l6, u32& l7) {
  const u32 p01 = __byte_perm(qa.y, qa.w, 0x7362);
  const u32 p23 = __byte_perm(qb.y, qb.w, 0x7362);
  l6 = __byte_perm(p01, p23, 0x5410);
  l7 = __byte_perm(p01, p23, 0x7632);
}

// Splits the two shares of K^T, refreshed with one mask, into limbs
__global__ void __launch_bounds__(256)
prepare_k_kernel(const int64_t* __restrict__ k0, const int64_t* __restrict__ k1, int8_t* __restrict__ kp0_pack, int8_t* __restrict__ kp1_pack, long long groups, int N, int K, u64 seed_r) {
  MaskBlock<PhiloxStream> mblk;
  __shared__ alignas(16) int8_t sP0[8192];
  __shared__ alignas(16) int8_t sP1[8192];
  const int n_tiles = N >> 5;
  const int k_tiles = K >> 5;
  const long long tiles_per_grp = static_cast<long long>(n_tiles) * k_tiles;
  const long long total_tiles = groups * tiles_per_grp;
  const int tid = threadIdx.x;
  const int nl0 = tid >> 4;
  const int kl_pair = (tid & 15) << 1;
  for (long long tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const long long grp = tile / tiles_per_grp;
    const int rem = static_cast<int>(tile - grp * tiles_per_grp);
    const int nt = rem / k_tiles;
    const int kt = rem - nt * k_tiles;
    const int k_base = (kt << 5) + kl_pair;
    u64 r_buf[4];
    draw4(mblk, seed_r, static_cast<u64>(tile) * 256ULL + static_cast<u64>(tid), r_buf);
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int nl = nl0 + (p << 4);
      const int n = (nt << 5) + nl;
      const long long idx0 = (grp * static_cast<long long>(N) + n) * static_cast<long long>(K) + k_base;
      const ulonglong2 q0 = *reinterpret_cast<const ulonglong2*>(k0 + idx0);
      const u64 u0_arr[2] = {q0.x, q0.y};
      #pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kl = kl_pair + e;
        const u64 y0 = opaque_add_u64(u0_arr[e], r_buf[(p << 1) + e]);
        int8_t b0[8];
        decompose_balanced_s8<8>(static_cast<int64_t>(y0), b0);
        const int off = swiz32_byte_off(nl, kl);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sP0[(j << 10) + off] = b0[j];
      }
      const ulonglong2 q1 = *reinterpret_cast<const ulonglong2*>(k1 + idx0);
      const u64 u1_arr[2] = {q1.x, q1.y};
      #pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kl = kl_pair + e;
        const u64 y1 = opaque_sub_u64(u1_arr[e], r_buf[(p << 1) + e]);
        int8_t b1[8];
        decompose_balanced_s8<8>(static_cast<int64_t>(y1), b1);
        const int off = swiz32_byte_off(nl, kl);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sP1[(j << 10) + off] = b1[j];
      }
    }
    __syncthreads();
    const size_t base = static_cast<size_t>(tile) * 8192ULL;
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

// z0 (IS_Z1 = false) or z1 of 64 x 32 outputs per block, K = 32
template <bool IS_Z1>
__global__ void __launch_bounds__(128, 1)
qk_software_kernel(const int64_t* __restrict__ Q0, const int64_t* __restrict__ Q1, const int8_t* __restrict__ Kp0_pack, const int8_t* __restrict__ Kp1_pack, int64_t* __restrict__ out_z,
                   const int64_t* __restrict__ sentp, int M, int N, int K, int G, int Gk, int yrep, u64 fseed) {
  constexpr int NT = 32;
  constexpr int TM = 64;
  constexpr int NREGS = 16;
  constexpr int STAGES = 3;
  constexpr size_t STAGE_BYTES = 8192ULL;
  constexpr uint32_t J_STRIDE_BYTES = 1024u;
  const int tid = threadIdx.x;
  const int cta_n = blockIdx.x;
  const int cta_m = blockIdx.y;
  const long long bi = static_cast<long long>(blockIdx.z);
  const long long past = static_cast<long long>(N - M);
  const long long fbase = bi * static_cast<long long>(M) * N;
  const long long N2 = static_cast<long long>(N >> 1);

  // tiles above the diagonal: no MMA, the sentinel is written
  if (static_cast<long long>(cta_n) * NT >= past + static_cast<long long>(cta_m + 1) * TM) {
    const u64 zv = static_cast<u64>(IS_Z1 ? (sentp ? sentp[0] : 0LL) : 0LL);
    const ulonglong2 zvec = make_ulonglong2(zv, zv);
    ulonglong2* zt2 = reinterpret_cast<ulonglong2*>(
        out_z + fbase + static_cast<long long>(cta_m * TM) * N + static_cast<long long>(cta_n) * NT);
    constexpr int nn2 = NT / 2;
    for (int e = tid; e < TM * nn2; e += 128) {
      const int r = e / nn2, c2 = e - r * nn2;
      zt2[static_cast<long long>(r) * N2 + c2] = zvec;
    }
    return;
  }
  extern __shared__ __align__(1024) int8_t sB_base[];
  const long long hh = bi / G;
  const long long gg = bi - hh * G;
  const long long bj = hh * Gk + static_cast<int>(gg) / yrep;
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
  const size_t q_row0_off = static_cast<size_t>(bi) * M * K + static_cast<size_t>(m_r0) * K;
  const size_t q_row_stride = static_cast<size_t>(8) * K;
  const size_t kp_grp_off = static_cast<size_t>(bj) * n_tiles * k_tiles * 8192ULL;

  // copies all limbs of the next 32 columns of B
  auto load_b = [&](int st_idx, int p, int kt) {
    const int8_t* Kp_cur = (IS_Z1 ? ((p == 1) ? Kp0_pack : Kp1_pack) : Kp0_pack) + kp_grp_off;
    const int8_t* src_brick = Kp_cur + (static_cast<size_t>(cta_n) * k_tiles + kt) * 8192ULL;
    int8_t* dst = sB_base + static_cast<size_t>(st_idx) * STAGE_BYTES;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int v = tid + (q << 7);
      cp_async_16b_uncond(dst + (v << 4), src_brick + (v << 4));
    }
  };
  auto advance = [&](int& p, int& kt) {
    if (++kt == k_tiles) { kt = 0; ++p; }
  };
  int ld_p = 0, ld_kt = 0;
  load_b(0, ld_p, ld_kt);
  cp_async_commit();
  advance(ld_p, ld_kt);
  if (1 < n_steps) {
    load_b(1, ld_p, ld_kt);
    advance(ld_p, ld_kt);
  }
  cp_async_commit();
  PrefetchA pf;
  {
    const int64_t* r0p = Q0 + q_row0_off;
    load_prefetch_a(pf, r0p, r0p + q_row_stride, 0, t);
  }
  MaskBlock<PhiloxStream> mblk;
  u64 rho = 0ull;
  u64 acc64[NREGS];
  if constexpr (IS_Z1) {
    rho = tile_mask(mblk, fseed, fbase, m_r0, n0 + (t << 1), N);
    #pragma unroll
    for (int r = 0; r < NREGS; ++r) acc64[r] = pin_sub_u64(0ull, rho);
  } else {
    #pragma unroll
    for (int r = 0; r < NREGS; ++r) acc64[r] = 0ull;
  }

  // sums of the limb pairs with i + j = d
  u32 S[8][NREGS];
  u32 rA[4][4];
  int step = 0, cur_st = 0, prev_st = 2;
  int pf_p = 0, pf_kt = 0;
  advance(pf_p, pf_kt);
  constexpr int NP = IS_Z1 ? 3 : 1;
  #pragma unroll 1
  for (int p = 0; p < NP; ++p) {
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
      #pragma unroll
      for (int r = 0; r < NREGS; ++r) S[d][r] = 0u;
    }
    for (int kt = 0; kt < k_tiles; ++kt, ++step) {
      cp_async_wait<1>();
      __syncthreads();
      const int8_t* sB_cur = sB_base + static_cast<size_t>(cur_st) * STAGE_BYTES;
      const uint64_t db0 = make_desc_sw32(sB_cur);
      unpack_lo2(pf.r0k0_a, pf.r0k0_b, rA[0][0], rA[1][0]);
      unpack_lo2(pf.r1k0_a, pf.r1k0_b, rA[0][1], rA[1][1]);
      unpack_lo2(pf.r0k1_a, pf.r0k1_b, rA[0][2], rA[1][2]);
      unpack_lo2(pf.r1k1_a, pf.r1k1_b, rA[0][3], rA[1][3]);
      unpack_mid2(pf.r0k0_a, pf.r0k0_b, rA[2][0], rA[3][0]);
      unpack_mid2(pf.r1k0_a, pf.r1k0_b, rA[2][1], rA[3][1]);
      unpack_mid2(pf.r0k1_a, pf.r0k1_b, rA[2][2], rA[3][2]);
      unpack_mid2(pf.r1k1_a, pf.r1k1_b, rA[2][3], rA[3][3]);
      #pragma unroll
      for (int i = 0; i < 4; ++i) fence_rA(rA[i]);
      #pragma unroll
      for (int d = 0; d < 8; ++d) fence_regs(S[d]);
      wg_arrive();
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint64_t db = desc_add_bytes(db0, static_cast<uint32_t>(j) * J_STRIDE_BYTES);
        const int imax = (8 - j < 4) ? (8 - j) : 4;
        #pragma unroll
        for (int i = 0; i < imax; ++i) {
          wgmma_64x32x32_u8s8_rs(S[i + j], rA[i], db, ScaleOut::One);
        }
      }
      wg_commit();
      wg_wait<0>();
      if (step + 2 < n_steps) {
        load_b(prev_st, ld_p, ld_kt);
        advance(ld_p, ld_kt);
      }
      cp_async_commit();
      unpack_hi2a(pf.r0k0_a, pf.r0k0_b, rA[0][0], rA[1][0]);
      unpack_hi2a(pf.r1k0_a, pf.r1k0_b, rA[0][1], rA[1][1]);
      unpack_hi2a(pf.r0k1_a, pf.r0k1_b, rA[0][2], rA[1][2]);
      unpack_hi2a(pf.r1k1_a, pf.r1k1_b, rA[0][3], rA[1][3]);
      unpack_hi2b(pf.r0k0_a, pf.r0k0_b, rA[2][0], rA[3][0]);
      unpack_hi2b(pf.r1k0_a, pf.r1k0_b, rA[2][1], rA[3][1]);
      unpack_hi2b(pf.r0k1_a, pf.r0k1_b, rA[2][2], rA[3][2]);
      unpack_hi2b(pf.r1k1_a, pf.r1k1_b, rA[2][3], rA[3][3]);
      #pragma unroll
      for (int i = 0; i < 4; ++i) fence_rA(rA[i]);
      wg_arrive();
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint64_t db = desc_add_bytes(db0, static_cast<uint32_t>(j) * J_STRIDE_BYTES);
        #pragma unroll
        for (int h = 0; h < 4 - j; ++h) {
          wgmma_64x32x32_u8s8_rs(S[4 + h + j], rA[h], db, ScaleOut::One);
        }
      }
      wg_commit();
      if (step + 1 < n_steps) {
        const int64_t* nr0 = ((IS_Z1 && pf_p >= 1) ? Q1 : Q0) + q_row0_off;
        load_prefetch_a(pf, nr0, nr0 + q_row_stride, pf_kt << 5, t);
        advance(pf_p, pf_kt);
      }
      wg_wait<0>();
      #pragma unroll
      for (int d = 0; d < 8; ++d) fence_regs(S[d]);
      prev_st = cur_st;
      if (++cur_st == STAGES) cur_st = 0;
    }
    #pragma unroll
    for (int r = 0; r < NREGS; ++r) {
      const u64 prod_r = horner_s32_to_u64(
          S[0][r], S[1][r], S[2][r], S[3][r],
          S[4][r], S[5][r], S[6][r], S[7][r]);
      if constexpr (IS_Z1) {
        acc64[r] = add_u64(acc64[r], prod_r);
      } else {
        acc64[r] = prod_r;
      }
    }
  }
  cp_async_wait<0>();

  // outputs, with one mask each
  const u64 sent_u64 = static_cast<u64>(IS_Z1 ? (sentp ? sentp[0] : 0LL) : 0LL);
  const long long diag_r0 = past + m_r0;
  const long long diag_r1 = past + m_r1;
  const bool tile_all_live =
      (static_cast<long long>(n0 + NT - 1) <= past + static_cast<long long>(cta_m * TM));
  ulonglong2* const out_r0_2 = reinterpret_cast<ulonglong2*>(out_z + fbase + static_cast<long long>(m_r0) * N);
  ulonglong2* const out_r1_2 = reinterpret_cast<ulonglong2*>(out_z + fbase + static_cast<long long>(m_r1) * N);
  if (!tile_all_live && static_cast<long long>(n0) > diag_r1) {
    const ulonglong2 svec = make_ulonglong2(sent_u64, sent_u64);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int col2 = (n0 + (c << 3) + (t << 1)) >> 1;
      out_r0_2[col2] = svec;
      out_r1_2[col2] = svec;
    }
    return;
  }
  const int nA = n0 + (t << 1);
  {
    u64 s0[8];
    if (tile_all_live || static_cast<long long>(nA) <= diag_r0) {
      draw8(mblk, fseed, mask_group(fbase, m_r0, nA, N), s0);
    } else {
      #pragma unroll
      for (int u = 0; u < 8; ++u) s0[u] = 0ull;
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int col0 = n0 + (c << 3) + (t << 1);
      const int col1 = col0 + 1;
      u64 v0a = acc64[c*4 + 0];
      u64 v0b = acc64[c*4 + 1];
      if constexpr (IS_Z1) {
        v0a = add_u64(v0a, sub_u64(rho, s0[2 * c + 0]));
        v0b = add_u64(v0b, sub_u64(rho, s0[2 * c + 1]));
      } else {
        v0a = add_u64(v0a, s0[2 * c + 0]);
        v0b = add_u64(v0b, s0[2 * c + 1]);
      }
      if (!tile_all_live) {
        v0a = (col0 > diag_r0) ? sent_u64 : v0a;
        v0b = (col1 > diag_r0) ? sent_u64 : v0b;
      }
      out_r0_2[col0 >> 1] = make_ulonglong2(v0a, v0b);
    }
  }
  {
    u64 s1[8];
    if (tile_all_live || static_cast<long long>(nA) <= diag_r1) {
      draw8(mblk, fseed, mask_group(fbase, m_r1, nA, N), s1);
    } else {
      #pragma unroll
      for (int u = 0; u < 8; ++u) s1[u] = 0ull;
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int col0 = n0 + (c << 3) + (t << 1);
      const int col1 = col0 + 1;
      u64 v1a = acc64[c*4 + 2];
      u64 v1b = acc64[c*4 + 3];
      if constexpr (IS_Z1) {
        v1a = add_u64(v1a, sub_u64(rho, s1[2 * c + 0]));
        v1b = add_u64(v1b, sub_u64(rho, s1[2 * c + 1]));
      } else {
        v1a = add_u64(v1a, s1[2 * c + 0]);
        v1b = add_u64(v1b, s1[2 * c + 1]);
      }
      if (!tile_all_live) {
        v1a = (col0 > diag_r1) ? sent_u64 : v1a;
        v1b = (col1 > diag_r1) ? sent_u64 : v1b;
      }
      out_r1_2[col0 >> 1] = make_ulonglong2(v1a, v1b);
    }
  }
}

// Tile of 64 x NT outputs. B lies in a ring of HS half stages in shared memory; a half stage holds 4 of the 8 limbs of 64 columns of K.
// NEXT_A: where the next 64 columns of A wait during the MMAs: 0 nowhere (loaded afterwards), 1 in 64 more registers,
//         2 in 32 more registers and in those of limbs 4 to 7, whose MMAs go first
template <int NT_, int HS_, int NEXT_A_, int BLOCKS_PER_SM_, int UNROLL_, bool STAGE_OUTPUTS_>
struct Form {
  static constexpr int NT = NT_, HS = HS_, NEXT_A = NEXT_A_, BLOCKS_PER_SM = BLOCKS_PER_SM_, UNROLL = UNROLL_;
  static constexpr bool STAGE_OUTPUTS = STAGE_OUTPUTS_;  // the accumulators move to shared memory before the masks are drawn
  static constexpr size_t HALF_STAGE = 8ULL * (NT / 32) * 1024, SMEM = HS * HALF_STAGE;
};
using Form32 = Form<32, 4, 1, 2, 1, false>;
using Form64 = Form<64, 3, 0, 3, 2, false>;
using Form128 = Form<128, 3, 2, 2, 4, true>;

// The same outputs with limb accumulation
template <class F, bool IS_Z1, bool MASKED>
__global__ void LIMB_LAUNCH_BOUNDS(128, F::BLOCKS_PER_SM)
qk_limb_kernel(const int64_t* __restrict__ Q0, const int64_t* __restrict__ Q1, const int8_t* __restrict__ Kp0_pack, const int8_t* __restrict__ Kp1_pack, int64_t* __restrict__ out_z,
               const int64_t* __restrict__ sentp, int M, int N, int K, int G, int Gk, int yrep, u64 fseed) {
  constexpr int NT = F::NT, TM = 64, NB = NT / 32, NREGS = NT / 2, HS = F::HS, NEXT_A = F::NEXT_A;
  constexpr size_t HS_BYTES = F::HALF_STAGE;
  const int tid = threadIdx.x;
  const int cta_n = blockIdx.x;
  const int cta_m = blockIdx.y;
  const long long bi = static_cast<long long>(blockIdx.z);
  const long long past = static_cast<long long>(N - M);
  const long long fbase = bi * static_cast<long long>(M) * N;

  // tiles above the diagonal: no MMA, the sentinel is written
  if (static_cast<long long>(cta_n) * NT >= past + static_cast<long long>(cta_m + 1) * TM) {
    const u64 zv = static_cast<u64>(IS_Z1 ? (sentp ? sentp[0] : 0LL) : 0LL);
    const ulonglong2 zvec = make_ulonglong2(zv, zv);
    int64_t* zt = out_z + fbase + static_cast<long long>(cta_m * TM) * N + static_cast<long long>(cta_n) * NT;
    const int nn2 = NT / 2;
    for (int e = tid; e < TM * nn2; e += 128) {
      const int r = e / nn2, c2 = e - r * nn2;
      *reinterpret_cast<ulonglong2*>(zt + static_cast<long long>(r) * N + (c2 << 1)) = zvec;
    }
    return;
  }
  extern __shared__ __align__(1024) int8_t sB_base[];
  const long long hh = bi / G;
  const long long gg = bi - hh * G;
  const long long bj = hh * Gk + static_cast<int>(gg) / yrep;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int t    = lane & 3;
  const int m_r0 = cta_m * TM + (warp << 4) + g;
  const int m_r1 = m_r0 + 8;
  const int n0   = cta_n * NT;
  const int n_tiles = N >> 5;
  const int k_tiles = K >> 5;
  const int ks = K >> 6;
  const int n_steps = IS_Z1 ? (3 * ks) : ks;
  const int n_half = 2 * n_steps;
  const size_t q_row0_off = static_cast<size_t>(bi) * M * K + static_cast<size_t>(m_r0) * K;
  const size_t q_row_stride = static_cast<size_t>(8) * K;
  const size_t kp_off = (static_cast<size_t>(bj) * n_tiles + static_cast<size_t>(cta_n) * NB) * k_tiles * 8192ULL;
  const size_t b_col = static_cast<size_t>(k_tiles) * 8192ULL;

  // copies half stage jh (limbs 0 to 3 or 4 to 7) of the next 64 columns of B
  int ld_p = 0, ld_kt = 0;
  auto load_half = [&](int slot, int jh) {
    const int8_t* src = (IS_Z1 ? ((ld_p == 1) ? Kp0_pack : Kp1_pack) : Kp0_pack) + kp_off + static_cast<size_t>(ld_kt) * 16384ULL + (jh << 12);
    int8_t* dst = sB_base + static_cast<size_t>(slot) * HS_BYTES;
    dst += ((tid >> 6) * NB) * 1024 + ((tid & 63) << 4);
    src += tid << 4;
    #pragma unroll
    for (int b = 0; b < NB; ++b)
      #pragma unroll
      for (int kh = 0; kh < 2; ++kh)
        #pragma unroll
        for (int q = 0; q < 2; ++q)
          cp_async_16b_uncond(dst + ((kh * 4 + q * 2) * NB + b) * 1024, src + static_cast<size_t>(b) * b_col + kh * 8192 + q * 2048);
    if (jh && ++ld_kt == ks) { ld_kt = 0; ++ld_p; }
  };
  #pragma unroll
  for (int h = 0; h < HS; ++h) {
    if (h < n_half) load_half(h, h & 1);
    if (HS == 3 || (h & 1)) cp_async_commit();
  }
  PrefetchA pf[2];
  auto load_A_half = [&](int kh, int p, int kt) {
    const int64_t* r0p = ((IS_Z1 && p >= 1) ? Q1 : Q0) + q_row0_off;
    load_prefetch_a(pf[kh], r0p, r0p + q_row_stride, (kt << 6) + 32 * kh, t);
  };
  auto load_A = [&](int p, int kt) { load_A_half(0, p, kt); load_A_half(1, p, kt); };
  load_A(0, 0);
  int a_p = 0, a_kt = 0;
  if (++a_kt == ks) { a_kt = 0; ++a_p; }
  u32 acc_lo[NREGS];
  u32 acc_hi[NREGS];
  #pragma unroll
  for (int r = 0; r < NREGS; ++r) acc_lo[r] = 0u;
  init_high_words(acc_hi);

  // z1 = Q0 K1 + Q1 K0 + Q1 K1, z0 = Q0 K0
  int s0 = 0;
  for (int step = 0; step < n_steps; ++step) {
    const int s1 = (s0 + 1 == HS) ? 0 : s0 + 1;
    if constexpr (HS == 4) { if (step == 0) cp_async_wait<1>(); else cp_async_wait<0>(); }
    else cp_async_wait<2>();
    __syncthreads();
    if constexpr (HS == 4) {
      if (step > 0) {
        const int old = (s0 == 0) ? 2 : 0;
        if (step + 1 < n_steps) { load_half(old, 0); load_half(old + 1, 1); }
        cp_async_commit();
      }
    }
    u32 rA[2][8][4];
    unpack_prefetch_to_rA(pf[0], rA[0]);
    unpack_prefetch_to_rA(pf[1], rA[1]);
    #pragma unroll
    for (int i = 0; i < 8; ++i) { fence_rA(rA[0][i]); fence_rA(rA[1][i]); }
    fence_regs(acc_lo);
    if constexpr (NEXT_A == 1) { if (step + 1 < n_steps) load_A(a_p, a_kt); }
    constexpr uint32_t LIMB = static_cast<uint32_t>(NB * 1024), KHALF = 4u * LIMB;
    // the registers of A belong to the running MMAs until the wait
    auto keep_A = [&](int i0, int i1) {
      #pragma unroll
      for (int kh = 0; kh < 2; ++kh)
        #pragma unroll
        for (int i = i0; i < i1; ++i)
          #pragma unroll
          for (int r = 0; r < 4; ++r) keep(rA[kh][i][r]);
    };
    // MMAs of limbs i0 <= i < i1 of A with limbs 4 jh to 4 jh + 3 of B, i + j < 8; at most n of them after the first skip
    auto pairs = [&](int jh, int i0, int i1, int skip, int n) {
      const uint64_t db = make_desc_sw32(sB_base + static_cast<size_t>(jh ? s1 : s0) * HS_BYTES);
      int c = 0;
      wg_arrive();
      #pragma unroll
      for (int jl = 0; jl < 4; ++jl) {
        const uint64_t db_k0 = desc_add_bytes(db, jl * LIMB), db_k1 = desc_add_bytes(db, KHALF + jl * LIMB);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (i < i0 || i >= i1 || i + 4 * jh + jl > 7) continue;
          if (c >= skip && c < skip + n) mma64_rs<NT>(acc_lo, acc_hi, i + 4 * jh + jl, rA[0][i], rA[1][i], db_k0, db_k1);
          ++c;
        }
      }
      wg_commit();
    };
    if constexpr (NEXT_A == 2) {
      if (step + 1 < n_steps) load_A_half(1, a_p, a_kt); else pf[1] = PrefetchA{};
      pairs(0, 4, 8, 0, 99);
      pairs(0, 0, 4, 0, 1);
      wg_wait<1>();
      keep_A(4, 8);
      if (step + 1 < n_steps) load_A_half(0, a_p, a_kt); else pf[0] = PrefetchA{};
      pairs(0, 0, 4, 1, 99);
    } else {
      pairs(0, 0, 8, 0, 99);
    }
    if constexpr (HS == 3) { cp_async_wait<1>(); __syncthreads(); }
    pairs(1, 0, 4, 0, 99);
    #pragma unroll
    for (int r = 0; r < NREGS; ++r) keep(acc_hi[r]);
    if constexpr (HS == 3) {
      wg_wait<1>();
      __syncthreads();
      if (2 * step + HS < n_half) load_half(s0, 1);
      cp_async_commit();
    }
    wg_wait<0>();
    keep_A(0, NEXT_A == 2 ? 4 : 8);
    fence_regs(acc_lo);
    if constexpr (NEXT_A == 0) { if (step + 1 < n_steps) load_A(a_p, a_kt); else { pf[0] = PrefetchA{}; pf[1] = PrefetchA{}; } }
    if (++a_kt == ks) { a_kt = 0; ++a_p; }
    if constexpr (HS == 3) {
      __syncthreads();
      if (2 * step + 1 + HS < n_half) load_half(s1, 0);
      cp_async_commit();
    }
    s0 += 2;
    if (s0 >= HS) s0 -= HS;
  }

  // outputs, with one mask each
  const u64 sent_u64 = static_cast<u64>(IS_Z1 ? (sentp ? sentp[0] : 0LL) : 0LL);
  const long long diag_r0 = past + m_r0;
  const long long diag_r1 = past + m_r1;
  const bool tile_all_live =
      (static_cast<long long>(n0 + NT - 1) <= past + static_cast<long long>(cta_m * TM));
  int64_t* out_r0 = out_z + fbase + static_cast<long long>(m_r0) * N;
  int64_t* out_r1 = out_z + fbase + static_cast<long long>(m_r1) * N;
  constexpr bool STAGE_ACC = MASKED && F::STAGE_OUTPUTS;
  const u32* s_lo = reinterpret_cast<const u32*>(sB_base) + tid;
  const u32* s_hi = s_lo + static_cast<size_t>(NREGS) * 128;
  if constexpr (STAGE_ACC) {
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < NREGS; ++r) {
      const_cast<u32*>(s_lo)[r * 128] = acc_lo[r];
      const_cast<u32*>(s_hi)[r * 128] = acc_hi[r];
    }
  }
  if constexpr (MASKED) {
    MaskBlock<PhiloxStream> mblk;
    #pragma unroll (F::UNROLL)
    for (int g4 = 0; g4 < NT / 32; ++g4) {
      const int g4_col_base = n0 + (g4 << 5);
      if (!tile_all_live && static_cast<long long>(g4_col_base) > diag_r1) {
        const ulonglong2 svec = make_ulonglong2(sent_u64, sent_u64);
        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          const int c = (g4 << 2) + jj;
          const int col0 = n0 + (c << 3) + (t << 1);
          *reinterpret_cast<ulonglong2*>(out_r0 + col0) = svec;
          *reinterpret_cast<ulonglong2*>(out_r1 + col0) = svec;
        }
        continue;
      }
      const int nA = g4_col_base + (t << 1);
      u64 s0v[8], s1v[8];
      draw8(mblk, fseed, mask_group(fbase, m_r0, nA, N), s0v);
      draw8(mblk, fseed, mask_group(fbase, m_r1, nA, N), s1v);
      #pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const int c = (g4 << 2) + jj;
        const int col0 = n0 + (c << 3) + (t << 1);
        const int col1 = col0 + 1;
        auto acc = [&](int r) -> u64 {
          if constexpr (STAGE_ACC) return (static_cast<u64>(s_hi[r * 128]) << 32) | s_lo[r * 128];
          else return (static_cast<u64>(acc_hi[r]) << 32) | acc_lo[r];
        };
        u64 v0a = acc(c * 4 + 0), v0b = acc(c * 4 + 1), v1a = acc(c * 4 + 2), v1b = acc(c * 4 + 3);
        if constexpr (IS_Z1) {
          v0a = sub_u64(v0a, s0v[2 * jj + 0]);
          v0b = sub_u64(v0b, s0v[2 * jj + 1]);
          v1a = sub_u64(v1a, s1v[2 * jj + 0]);
          v1b = sub_u64(v1b, s1v[2 * jj + 1]);
        } else {
          v0a = add_u64(v0a, s0v[2 * jj + 0]);
          v0b = add_u64(v0b, s0v[2 * jj + 1]);
          v1a = add_u64(v1a, s1v[2 * jj + 0]);
          v1b = add_u64(v1b, s1v[2 * jj + 1]);
        }
        if (!tile_all_live) {
          v0a = (col0 > diag_r0) ? sent_u64 : v0a;
          v0b = (col1 > diag_r0) ? sent_u64 : v0b;
          v1a = (col0 > diag_r1) ? sent_u64 : v1a;
          v1b = (col1 > diag_r1) ? sent_u64 : v1b;
        }
        *reinterpret_cast<ulonglong2*>(out_r0 + col0) = make_ulonglong2(v0a, v0b);
        *reinterpret_cast<ulonglong2*>(out_r1 + col0) = make_ulonglong2(v1a, v1b);
      }
    }
  } else {
    #pragma unroll
    for (int c = 0; c < NT / 8; ++c) {
      const int col0 = n0 + (c << 3) + (t << 1);
      const int col1 = col0 + 1;
      u64 v0a = (static_cast<u64>(acc_hi[c*4+0]) << 32) | acc_lo[c*4+0];
      u64 v0b = (static_cast<u64>(acc_hi[c*4+1]) << 32) | acc_lo[c*4+1];
      u64 v1a = (static_cast<u64>(acc_hi[c*4+2]) << 32) | acc_lo[c*4+2];
      u64 v1b = (static_cast<u64>(acc_hi[c*4+3]) << 32) | acc_lo[c*4+3];
      if (!tile_all_live) {
        v0a = (col0 > diag_r0) ? sent_u64 : v0a;
        v0b = (col1 > diag_r0) ? sent_u64 : v0b;
        v1a = (col0 > diag_r1) ? sent_u64 : v1a;
        v1b = (col1 > diag_r1) ? sent_u64 : v1b;
      }
      *reinterpret_cast<ulonglong2*>(out_r0 + col0) = make_ulonglong2(v0a, v0b);
      *reinterpret_cast<ulonglong2*>(out_r1 + col0) = make_ulonglong2(v1a, v1b);
    }
  }
}

struct Shape { int G, Gk, S, K; };

template <class F, bool IS_Z1, bool MASKED>
void pass(const Shape& s, const int64_t* Q, const int8_t* kp, int64_t* z, const int64_t* sentinel, u64 seed) {
  static const cudaError_t set = cudaFuncSetAttribute(qk_limb_kernel<F, IS_Z1, MASKED>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(F::SMEM));
  check(set);
  qk_limb_kernel<F, IS_Z1, MASKED><<<dim3(s.S / F::NT, s.S / 64, s.G), 128, F::SMEM>>>(
      Q, Q + 1LL * s.G * s.S * s.K, kp, kp + 8LL * s.Gk * s.S * s.K, z, sentinel, s.S, s.S, s.K, s.G, s.Gk, s.G / s.Gk, seed);
}
template <bool IS_Z1>
void software_pass(const Shape& s, const int64_t* Q, const int8_t* kp, int64_t* z, const int64_t* sentinel, u64 seed) {
  qk_software_kernel<IS_Z1><<<dim3(s.S / 32, s.S / 64, s.G), 128, 3 * 8192>>>(
      Q, Q + 1LL * s.G * s.S * s.K, kp, kp + 8LL * s.Gk * s.S * s.K, z, sentinel, s.S, s.S, s.K, s.G, s.Gk, s.G / s.Gk, seed);
}

template <class F>
void run(const char* model, const Shape& s) {
  const long long nq = 1LL * s.G * s.S * s.K, nk = 1LL * s.Gk * s.S * s.K, nz = 1LL * s.G * s.S * s.S;
  Buffer<int64_t> Q(2 * nq), K(2 * nk), Z(2 * nz), Z_limb(2 * nz), sentinel(1);
  Buffer<int8_t> kp(16 * nk);
  const int64_t minus = -10000 * 65536LL;
  shares(Q, nq, 1); shares(K, nk, 2);
  check(cudaMemcpy(sentinel, &minus, sizeof(minus), cudaMemcpyHostToDevice));
  auto prepare = [&] { prepare_k_kernel<<<std::min(65535LL, nk / 1024), 256>>>(K, K + nk, kp, kp + 8 * nk, s.Gk, s.S, s.K, 3); };
  auto software = [&] { software_pass<true>(s, Q, kp, Z + nz, sentinel, 4); software_pass<false>(s, Q, kp, Z, sentinel, 4); };
  auto limbs = [&] { pass<F, true, true>(s, Q, kp, Z_limb + nz, sentinel, 4); pass<F, false, true>(s, Q, kp, Z_limb, sentinel, 4); };
  auto limbs_no_masks = [&] { pass<F, true, false>(s, Q, kp, Z_limb + nz, sentinel, 4); pass<F, false, false>(s, Q, kp, Z_limb, sentinel, 4); };
#if EXACT
  prepare(); software(); limbs();
  const int masked = different(Z, Z_limb, nz, nz);
  limbs_no_masks();
  printf("%s,%d: %d and, without masks, %d of %lld outputs differ\n", model, s.S, masked, different(Z, Z_limb, nz, nz), nz);
#else
  const auto a = median_us({prepare, software}, 5, 20), b = median_us({software, limbs, limbs_no_masks}, 5, 20);
  printf("%s,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n", model, s.S, a[1], a[0], b[1], b[2], a[0], std::max(0.0, b[1] - b[2]));
#endif
  fflush(stdout);
}
}  // namespace limb

int main() {
  using namespace limb;
  if (!EXACT) puts("model,prompt,software,software_prepare_k,latc,latc_gemm,latc_prepare_k,masks");
  for (int model = 0; model < 2; ++model) {
    const char* name = model ? "Qwen3-14B" : "Llama-3-8B";
    for (int S = 128; S <= 4096; S *= 2) {
      const Shape s{model ? 40 : 32, 8, S, 128};
      if (S == 128) run<Form32>(name, s);
      else if (model && S == 256) run<Form128>(name, s);
      else run<Form64>(name, s);
    }
  }
}
