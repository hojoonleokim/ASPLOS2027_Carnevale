// GEMM of two secret operands on Tensor Cores (H100): general product and P * V of Table 2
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

using namespace cute;

// wgmma tile: one warpgroup (128 threads) computes a 64 x NT output block.
// NT = 128 matches the PV head dim in one tile and the QK N is 128-tiled.
static constexpr int WG_NT = 128;
static constexpr int WG_BLK_K = 128;   // int8 SW128 smem atom K-extent

// Masking helpers
template <class RNG>
static __device__ __forceinline__ u64 wg_mask_rho(
    const MaskBlock<RNG>& mblk, u64 fseed, long long fbase,
    int row0, int col0, int N) {
  return pb_philox64<RNG>(mblk, fseed, 0x8000000000000000ull +
                                (u64)(fbase + (long long)row0 * N + col0));
}

static __device__ __forceinline__ u64 wg_opaque_sub(u64 a, u64 b) {
  u64 r; asm("sub.u64 %0, %1, %2;" : "=l"(r) : "l"(a), "l"(b)); return r;
}

template <int NP>
static CUTE_DEVICE void wg_cursor_advance_c(int& pt, int& pp, int& pi, int& pk,
                                            int glo, int geff) {
  if (++pk == geff) {
    pk = glo;
    if (++pi > pt) {
      pi = 0;
      if (++pp == NP) {
        pp = 0;
        --pt;
      }
    }
  }
  if (pt < 0) {
    pt = 0;
    pp = 0;
    pi = 0;
    pk = glo;
  }
}
static __device__ __forceinline__ u64 wg_opaque_add(u64 a, u64 b) {
  u64 r; asm("add.u64 %0, %1, %2;" : "=l"(r) : "l"(a), "l"(b)); return r;
}
// Volatile 64-bit helpers: keep ptxas from eliminating precomputed `inj = (rho<<8)-rho` and rematerializing raw
// `R_rho_lo * 0xff` via IMAD.WIDE.U32 inside the t-loop.
static __device__ __forceinline__ u64 wg_pin_sub_u64(u64 a, u64 b) {
  u64 r; asm volatile("sub.u64 %0, %1, %2;" : "=l"(r) : "l"(a), "l"(b)); return r;
}
static __device__ __forceinline__ u64 wg_pin_add_u64(u64 a, u64 b) {
  u64 r; asm volatile("add.u64 %0, %1, %2;" : "=l"(r) : "l"(a), "l"(b)); return r;
}
// Identity byte-permute barrier preventing ptxas from peephole-fusing adjacent
// 64-bit sub/add into a 3-input IADD3 / IADD3.X (e.g., acc64 + rho - s).
static __device__ __forceinline__ u64 wg_pin_bar_u64(u64 x) {
  unsigned int xl = (unsigned int)x, xh = (unsigned int)(x >> 32);
  unsigned int rl, rh;
  asm volatile("prmt.b32 %0, %2, 0, 0x3210;\n\tprmt.b32 %1, %3, 0, 0x3210;"
               : "=r"(rl), "=r"(rh) : "r"(xl), "r"(xh));
  return ((u64)rh << 32) | (u64)rl;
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
    // Disjoint bits: ((nA >> 5) << 2) has bits 0..1 clear and ((nA & 7) >> 1) is in [0..3].
    const u64 col_part = (u64)(((nA >> 5) << 2) | ((nA & 7) >> 1));
    return ((u64)(fbase >> 3) + (u64)rowA * (u64)(N >> 3)) + col_part;
  } else {
    return wg_packed_s_blk8_key(fbase, rowA, nA, N);
  }
}

static __device__ __forceinline__ void wg_unpack4_centered_to_8u32(
    u64 v0, u64 v1, u64 v2, u64 v3,
    uint32_t& l0, uint32_t& l1, uint32_t& l2, uint32_t& l3,
    uint32_t& l4, uint32_t& l5, uint32_t& l6, uint32_t& l7) {
  constexpr u64 kFlip = 0x8080808080808080ull;
  v0 ^= kFlip; v1 ^= kFlip; v2 ^= kFlip; v3 ^= kFlip;
  const uint32_t a0 = (uint32_t)v0, a1 = (uint32_t)v1;
  const uint32_t a2 = (uint32_t)v2, a3 = (uint32_t)v3;
  const uint32_t p01_lo = __byte_perm(a0, a1, 0x5140);
  const uint32_t p01_hi = __byte_perm(a0, a1, 0x7362);
  const uint32_t p23_lo = __byte_perm(a2, a3, 0x5140);
  const uint32_t p23_hi = __byte_perm(a2, a3, 0x7362);
  l0 = __byte_perm(p01_lo, p23_lo, 0x5410);
  l1 = __byte_perm(p01_lo, p23_lo, 0x7632);
  l2 = __byte_perm(p01_hi, p23_hi, 0x5410);
  l3 = __byte_perm(p01_hi, p23_hi, 0x7632);

  const uint32_t b0 = (uint32_t)(v0 >> 32), b1 = (uint32_t)(v1 >> 32);
  const uint32_t b2 = (uint32_t)(v2 >> 32), b3 = (uint32_t)(v3 >> 32);
  const uint32_t q01_lo = __byte_perm(b0, b1, 0x5140);
  const uint32_t q01_hi = __byte_perm(b0, b1, 0x7362);
  const uint32_t q23_lo = __byte_perm(b2, b3, 0x5140);
  const uint32_t q23_hi = __byte_perm(b2, b3, 0x7362);
  l4 = __byte_perm(q01_lo, q23_lo, 0x5410);
  l5 = __byte_perm(q01_lo, q23_lo, 0x7632);
  l6 = __byte_perm(q01_hi, q23_hi, 0x5410);
  l7 = __byte_perm(q01_hi, q23_hi, 0x7632);
}

static __device__ __forceinline__ void wg_prep_a_store8(
    const i64* __restrict__ src, int8_t* __restrict__ dst,
    long long base, int K, int k0) {
  const ulonglong2 q0 = *reinterpret_cast<const ulonglong2*>(src + base + 0);
  const ulonglong2 q1 = *reinterpret_cast<const ulonglong2*>(src + base + 2);
  const ulonglong2 q2 = *reinterpret_cast<const ulonglong2*>(src + base + 4);
  const ulonglong2 q3 = *reinterpret_cast<const ulonglong2*>(src + base + 6);
  uint32_t lo[8], hi[8];
  wg_unpack4_centered_to_8u32(q0.x, q0.y, q1.x, q1.y,
      lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7]);
  wg_unpack4_centered_to_8u32(q2.x, q2.y, q3.x, q3.y,
      hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7]);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    *reinterpret_cast<uint2*>(dst + (long long)i * K + k0) = make_uint2(lo[i], hi[i]);
  }
}

static __global__ void pb_prep_a_hpc_kernel_vec(
    const i64* __restrict__ x0, const i64* __restrict__ x1,
    int8_t* __restrict__ aL0, int8_t* __restrict__ aL1,
    long long total8, int K) {
  const int K8 = K >> 3;
  const long long stride = (long long)gridDim.x * blockDim.x;
  for (long long idx8 = (long long)blockIdx.x * blockDim.x + threadIdx.x;
       idx8 < total8; idx8 += stride) {
    const long long row = idx8 / K8;
    const int k8 = (int)(idx8 - row * K8);
    const int k0 = k8 << 3;
    const long long base = row * (long long)K + k0;
    const long long row_out = row * (long long)(8 * K);
    wg_prep_a_store8(x0, aL0 + row_out, base, K, k0);
    wg_prep_a_store8(x1, aL1 + row_out, base, K, k0);
  }
}

// Vectorized 8-element signed limb refresh + STG.64 store for ONE share plane.
// Processes y0 and y1 in strictly separate calls so the two shares never coexist
// in registers (mask-first share refresh).
template <bool ADD_R>
static __device__ __forceinline__ u64 wg_prep_b_refresh_store8(
    const i64* __restrict__ y, const u64 (&r_buf)[8],
    int8_t* __restrict__ dst_row, long long base_idx, int K, int k0) {
  u64 part = 0ull;
  uint32_t lo[8], hi[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) { lo[j] = 0u; hi[j] = 0u; }
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const ulonglong2 qv = *reinterpret_cast<const ulonglong2*>(y + base_idx + (q << 1));
    const u64 pair_v[2] = {qv.x, qv.y};
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int u = (q << 1) + e;
      const u64 yp = ADD_R ? wg_opaque_add(pair_v[e], r_buf[u])
                           : wg_opaque_sub(pair_v[e], r_buf[u]);
      part += yp;
      int8_t s[8];
      pb_split_signed(yp, s);
      if (u < 4) {
        const int sh = u << 3;
#pragma unroll
        for (int j = 0; j < 8; ++j) lo[j] |= ((uint32_t)(uint8_t)s[j]) << sh;
      } else {
        const int sh = (u - 4) << 3;
#pragma unroll
        for (int j = 0; j < 8; ++j) hi[j] |= ((uint32_t)(uint8_t)s[j]) << sh;
      }
    }
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    *reinterpret_cast<uint2*>(dst_row + (long long)(7 - j) * K + k0) = make_uint2(lo[j], hi[j]);
  }
  return part;
}

// Refresh of B: 16 threads per row, 8 rows per thread block
template <class RNG>
static __global__ void pb_prep_b_hpc_packed_kernel(
    const i64 *y0, const i64 *y1, int8_t *bL0, int8_t *bL1,
    i64 *cc0, i64 *cc1, u64 seed_, long long rows, int K,
    const int64_t *__restrict__ seedp, int seed_idx) {
  MaskBlock<RNG> mblk;
  const u64 seed = seedp ? (u64)seedp[seed_idx] : seed_;
  const int K8 = K >> 3;
  const int tid = (int)threadIdx.x;
  const long long row = (long long)blockIdx.x * 8 + (tid >> 4);
  const int lane16 = tid & 15;
  u64 part0 = 0, part1 = 0;
  if (row < rows) {
    int8_t *r0 = bL0 + row * (long long)(8 * K);
    int8_t *r1 = bL1 + row * (long long)(8 * K);
#pragma unroll 1
    for (int k8 = lane16; k8 < K8; k8 += 16) {
      u64 r_buf[8];
      wg_packed_draw8<RNG>(mblk, seed, (u64)(row * (long long)K8 + k8), r_buf);
      const int k0 = k8 << 3;
      const long long base_idx = row * (long long)K + k0;
      part0 += wg_prep_b_refresh_store8<true>(y0, r_buf, r0, base_idx, K, k0);
      part1 += wg_prep_b_refresh_store8<false>(y1, r_buf, r1, base_idx, K, k0);
    }
  }
#pragma unroll
  for (int d = 8; d > 0; d >>= 1) {
    part0 += __shfl_down_sync(0xffffffffu, part0, d, 16);
    part1 += __shfl_down_sync(0xffffffffu, part1, d, 16);
  }
  if (row < rows && lane16 == 0) {
    cc0[row] = (i64)(part0 * 0x8080808080808080ull);
    cc1[row] = (i64)(part1 * 0x8080808080808080ull);
  }
}

// Packed B-refresh prefix prep kernel (causal == 2): 16 consecutive threads
// cover each 128-element k-tile (8 k elements/thread = 1 ChaCha20 block/thread),
// with 128 threads/CTA = 8 tiles/CTA, LDG.128 + STG.64, and 16-lane warp-reduce.
template <class RNG>
static __global__ void pb_prep_b_hpc_pfx_packed_kernel(
    const i64 *y0, const i64 *y1, int8_t *bL0, int8_t *bL1,
    i64 *pfx0, i64 *pfx1, u64 seed_, long long rows, int K, int N, int gK,
    const int64_t *__restrict__ seedp, int seed_idx) {
  MaskBlock<RNG> mblk;
  const u64 seed = seedp ? (u64)seedp[seed_idx] : seed_;
  const int tid = (int)threadIdx.x;
  const long long tile_id = (long long)blockIdx.x * 8 + (tid >> 4);
  const int lane16 = tid & 15;
  const long long total_tiles = rows * (long long)gK;
  u64 part0 = 0, part1 = 0;
  long long row = 0;
  int kt = 0;
  if (tile_id < total_tiles) {
    row = tile_id / gK;
    kt = (int)(tile_id - row * gK);
    const int K8 = K >> 3;
    const int k8 = kt * 16 + lane16;
    const int k0 = k8 << 3;
    int8_t *r0 = bL0 + row * (long long)(8 * K);
    int8_t *r1 = bL1 + row * (long long)(8 * K);
    u64 r_buf[8];
    wg_packed_draw8<RNG>(mblk, seed, (u64)(row * (long long)K8 + k8), r_buf);
    const long long base_idx = row * (long long)K + k0;
    part0 = wg_prep_b_refresh_store8<true>(y0, r_buf, r0, base_idx, K, k0);
    part1 = wg_prep_b_refresh_store8<false>(y1, r_buf, r1, base_idx, K, k0);
  }
  // Full-warp 16-lane sub-warp reduction (all 32 lanes participate cleanly)
#pragma unroll
  for (int d = 8; d > 0; d >>= 1) {
    part0 += __shfl_down_sync(0xffffffffu, part0, d, 16);
    part1 += __shfl_down_sync(0xffffffffu, part1, d, 16);
  }
  if (tile_id < total_tiles && lane16 == 0) {
    const long long bj = row / N;
    const int n = (int)(row - bj * N);
    const long long base = bj * (long long)(gK + 1) * N + n;
    pfx0[base + (long long)(kt + 1) * N] = (i64)(part0 * 0x8080808080808080ull);
    pfx1[base + (long long)(kt + 1) * N] = (i64)(part1 * 0x8080808080808080ull);
  }
}

static constexpr int WG_WS_RPROD = 40;    // registers of the copy threads
static constexpr int WG_WS_RCONS = 232;   // registers of the MMA threads

template <int NT, int BLK_K, int STAGES, int WGS, bool CG, int KP, int CAUSAL,
          class RNG>
__global__ void __launch_bounds__(128 * (WGS + 1), 1)
wgmma_tc_hpcz1_ws_kernel(const int8_t* A0, const int8_t* A1, const int8_t* B0,
                         const int8_t* B1, const int64_t* cc0p,
                         const int64_t* cc1p, int64_t* z1, int M, int N,
                         int gemmK, int NL, int LVLS, long long bsA,
                         long long bsB, long long bsC, int bsCC, int G, int Gk,
                         int yrep, u64 fseed_,
                         const int64_t* __restrict__ starts,
                         const int64_t* __restrict__ seedp, int seed_idx) {
  MaskBlock<RNG> mblk;
  const u64 fseed = seedp ? (u64)seedp[seed_idx] : fseed_;
  using Tile = wgl::WgTile<64 * WGS, NT, BLK_K, STAGES, WGS, CG>;
  constexpr int TM = 64 * WGS;
  constexpr int CONS_T = 128 * WGS;
  static_assert(STAGES >= 2 + KP, "ws ring needs STAGES >= 2 + KP");

  extern __shared__ __align__(1024) int8_t smem_base[];
  int8_t* smem = smem_base + wg_mask_bytes<RNG>();
  uint64_t* full =
      reinterpret_cast<uint64_t*>(smem + Tile::kSmemA + Tile::kSmemB);
  uint64_t* empty = full + STAGES;
  const int tid = threadIdx.x;
  const int cta_n = blockIdx.x;
  const int cta_m = blockIdx.y;
  const long long bi = blockIdx.z;
  const long long hh = bi / G;
  const long long gg = bi - hh * G;
  const long long bj = hh * Gk + (int)gg / yrep;

  const int lda = NL * gemmK;
  const int ldb = LVLS * gemmK;
  const int g = gemmK / BLK_K;

  int geff = g;
  int glo = 0;
  if constexpr (CAUSAL == 2) {
    long long ke = (long long)(gemmK - M) + (long long)(cta_m + 1) * TM;
    if (ke > gemmK) ke = gemmK;
    int ge = (int)((ke + BLK_K - 1) / BLK_K);
    geff = ge < 1 ? 1 : (ge > g ? g : ge);
    if (starts != nullptr) {
      long long lo = starts[bi];
      const long long bmin = (long long)(gemmK - M) + (long long)cta_m * TM;
      if (lo > bmin) lo = bmin;
      if (lo < 0) lo = 0;
      glo = (int)(lo >> 7);
      if (glo >= geff) glo = geff - 1;
      if (glo < 0) glo = 0;
    }
  }

  if (tid < 2 * STAGES) {
    if (tid < STAGES)
      wgl::wg_mbar_init(&full[tid], 128);
    else
      wgl::wg_mbar_init(&empty[tid - STAGES], CONS_T);
  }
  wgl::wg_mbar_fence_init();
  __syncthreads();   // the ONLY cta-wide barrier; precedes the role split

  Tensor sA = make_tensor(make_smem_ptr(smem), Tile::sA_layout());
  Tensor sB = make_tensor(make_smem_ptr(smem + Tile::kSmemA), Tile::sB_layout());

  const int8_t* Ab0 = A0 + bi * bsA + (long long)(cta_m * TM) * lda;
  const int8_t* Ab1 = A1 + bi * bsA + (long long)(cta_m * TM) * lda;
  const int8_t* Bb0 = B0 + bj * bsB + (long long)(cta_n * NT) * ldb;
  const int8_t* Bb1 = B1 + bj * bsB + (long long)(cta_n * NT) * ldb;
  const int total = 3 * (geff - glo) * (NL * (NL + 1) / 2);

  if (tid >= CONS_T) {
    // ------------------------------ producer ------------------------------
    cutlass::arch::warpgroup_reg_dealloc<WG_WS_RPROD>();
    auto cpyP = wgl::wg_ws_cpy_prod<Tile>();
    ThrCopy tcp = cpyP.get_slice(tid - CONS_T);
    Tensor tAsA = tcp.partition_D(as_position_independent_swizzle_tensor(sA));
    Tensor tBsB = tcp.partition_D(as_position_independent_swizzle_tensor(sB));
    int pt = NL - 1, pp = 0, pk = glo, s = 0;
    int pi = 0;   // limb of A (CAUSAL == 2)
    uint32_t e_phase = 1;
    for (int i = 0; i < total; ++i) {
      if (i >= STAGES) wgl::wg_mbar_wait(&empty[s], e_phase);
      const int8_t* ap = (pp == 0) ? Ab0 : Ab1;
      const int8_t* bp = (pp == 1) ? Bb0 : Bb1;
      if constexpr (CAUSAL == 2) {
        wgl::wg_stage_copy<TM, BLK_K>(cpyP, tcp, ap, lda, pi * g + pk, tAsA,
                                      s);
        wgl::wg_stage_copy<NT, BLK_K>(cpyP, tcp, bp, ldb,
                                      (LVLS - 1 - pt + pi) * g + pk, tBsB, s);
        wgl::wg_mbar_arrive_cpasync(&full[s]);
        wg_cursor_advance_c<3>(pt, pp, pi, pk, glo, geff);
      } else {
        wgl::wg_stage_copy<TM, BLK_K>(cpyP, tcp, ap, lda, pk, tAsA, s);
        wgl::wg_stage_copy<NT, BLK_K>(cpyP, tcp, bp, ldb,
                                      (LVLS - 1 - pt) * g + pk, tBsB, s);
        wgl::wg_mbar_arrive_cpasync(&full[s]);
        wgl::wg_cursor_advance<3>(pt, pp, pk, g);
      }
      if (++s == STAGES) { s = 0; e_phase ^= 1; }
    }
    return;
  }

  // ------------------------------ consumers ------------------------------
  cutlass::arch::warpgroup_reg_alloc<WG_WS_RCONS>();
  auto mma = Tile::mma();
  auto mma0 = Tile::mma();
  mma0.accumulate_ = GMMA::ScaleOut::Zero;
  ThrMMA thr = mma.get_slice(tid);
  Tensor tCrA = thr.make_fragment_A(thr.partition_A(sA));
  Tensor tCrB = thr.make_fragment_B(thr.partition_B(sB));
  Tensor acc = partition_fragment_C(mma, Shape<Int<TM>, Int<NT>>{});
  constexpr int kAcc = decltype(size(acc))::value;
  Tensor cD = make_identity_tensor(Shape<Int<TM>, Int<NT>>{});
  Tensor tCcD = thr.partition_C(cD);

  auto layA3 = tCrA(_, _, _, 0).layout();
  auto layB3 = tCrB(_, _, _, 0).layout();
  auto itA_base = tCrA(_, _, _, 0).data();
  auto itB_base = tCrB(_, _, _, 0).data();
  constexpr uint32_t stepA = (uint32_t)TM * BLK_K / 16;
  constexpr uint32_t stepB = (uint32_t)NT * BLK_K / 16;
  auto itA = itA_base;
  auto itB = itB_base;

  const int64_t* cc0b = cc0p + bj * (long long)bsCC;
  const int64_t* cc1b = cc1p + bj * (long long)bsCC;
  const int64_t* cc0lo = nullptr;
  const int64_t* cc1lo = nullptr;
  if constexpr (CAUSAL == 2) {
    cc0b = cc0p + (bj * (long long)(g + 1) + geff) * (long long)bsCC;
    cc1b = cc1p + (bj * (long long)(g + 1) + geff) * (long long)bsCC;
    cc0lo = cc0p + (bj * (long long)(g + 1) + glo) * (long long)bsCC;
    cc1lo = cc1p + (bj * (long long)(g + 1) + glo) * (long long)bsCC;
  }
  const long long fbase = bi * bsC;
  const int row0 = cta_m * TM + get<0>(tCcD(0));
  const int col0 = cta_n * NT + get<1>(tCcD(0));
  const u64 rho = wg_mask_rho(mblk, fseed, fbase, row0, col0, N);
  const u64 inj = wg_pin_sub_u64(rho << 8, rho);

  u64 acc64[kAcc];
  CUTE_UNROLL
  for (int e = 0; e < kAcc; ++e) acc64[e] = 0ull;

  int rr = 0, rel_s = 0;
  uint32_t f_phase = 0;
  int c = 0, R = 0;   // tiles consumed / stages released (global, monotonic)

  for (int t = NL - 1; t >= 0; --t) {
    const int ntiles = (t + 1) * (geff - glo);
    CUTE_UNROLL
    for (int e = 0; e < kAcc; ++e) acc64[e] = wg_pin_add_u64(acc64[e] << 8, inj);

    for (int p = 0; p < 3; ++p) {
      {
        wgl::wg_mbar_wait(&full[rr], f_phase);
        warpgroup_fence_operand(acc);
        warpgroup_arrive();
        {
          Tensor tArA = make_tensor(itA, layA3);
          Tensor tBrB = make_tensor(itB, layB3);
          cute::gemm(mma0, tArA(_, _, 0), tBrB(_, _, 0), acc);
          CUTE_UNROLL
          for (int kk = 1; kk < size<2>(tCrA); ++kk)
            cute::gemm(mma, tArA(_, _, kk), tBrB(_, _, kk), acc);
        }
        warpgroup_commit_batch();
        warpgroup_wait<KP>();
        warpgroup_fence_operand(acc);
        ++c;
        if (c - R > KP) {
          wgl::wg_mbar_arrive(&empty[rel_s]);
          ++R; rel_s = (rel_s + 1 == STAGES) ? 0 : rel_s + 1;
        }
        if (++rr == STAGES) { rr = 0; f_phase ^= 1; }
        itA = (rr == 0) ? itA_base : itA + stepA;
        itB = (rr == 0) ? itB_base : itB + stepB;
      }
      for (int kt = 1; kt < ntiles; ++kt) {
        wgl::wg_mbar_wait(&full[rr], f_phase);
        warpgroup_fence_operand(acc);
        warpgroup_arrive();
        {
          Tensor tArA = make_tensor(itA, layA3);
          Tensor tBrB = make_tensor(itB, layB3);
          CUTE_UNROLL
          for (int kk = 0; kk < size<2>(tCrA); ++kk)
            cute::gemm(mma, tArA(_, _, kk), tBrB(_, _, kk), acc);
        }
        warpgroup_commit_batch();
        warpgroup_wait<KP>();
        warpgroup_fence_operand(acc);
        ++c;
        if (c - R > KP) {
          wgl::wg_mbar_arrive(&empty[rel_s]);
          ++R; rel_s = (rel_s + 1 == STAGES) ? 0 : rel_s + 1;
        }
        if (++rr == STAGES) { rr = 0; f_phase ^= 1; }
        itA = (rr == 0) ? itA_base : itA + stepA;
        itB = (rr == 0) ? itB_base : itB + stepB;
      }
      if constexpr (KP > 0) {
        warpgroup_wait<0>();
        warpgroup_fence_operand(acc);
      }
      while (R < c) {   // mma_tail drain: release the KP still-held stages
        wgl::wg_mbar_arrive(&empty[rel_s]);
        ++R; rel_s = (rel_s + 1 == STAGES) ? 0 : rel_s + 1;
      }
      CUTE_UNROLL
      for (int e = 0; e < kAcc; ++e)
        acc64[e] = acc64[e] + (u64)(long long)(int)acc(e);
    }
  }

  static_assert(kAcc % 16 == 0, "packed WGMMA epilogue expects kAcc % 16 == 0");

  const long long N2 = (long long)(N >> 1);
  ulonglong2* const z1_2 = reinterpret_cast<ulonglong2*>(z1 + fbase);

  CUTE_UNROLL
  for (int g = 0; g < kAcc; g += 16) {
    CUTE_UNROLL
    for (int rh = 0; rh < 2; ++rh) {
      const int e0 = g + 2 * rh;
      const int rowA = cta_m * TM + get<0>(tCcD(e0));
      const int nA = cta_n * NT + get<1>(tCcD(e0));
      if (rowA >= M) continue;

      u64 s_buf[8];
      if (nA < N) {
        wg_packed_draw8<RNG>(mblk, fseed, wg_packed_s_blk8_key_rng<RNG>(fbase, rowA, nA, N), s_buf);
      } else {
        #pragma unroll
        for (int u = 0; u < 8; ++u) s_buf[u] = 0ull;
      }
      CUTE_UNROLL
      for (int jj = 0; jj < 4; ++jj) {
        const int ea = g + 4 * jj + 2 * rh;
        const int na = cta_n * NT + get<1>(tCcD(ea));
        if (na + 1 >= N) continue;
        long long vpair[2];
        CUTE_UNROLL
        for (int cc_i = 0; cc_i < 2; ++cc_i) {
          const int e = ea + cc_i;
          const int n = na + cc_i;
          u64 cc0v = (u64)__ldg(cc0b + n);
          u64 cc1v = (u64)__ldg(cc1b + n);
          if constexpr (CAUSAL == 2) {
            cc0v = wg_pin_bar_u64(wg_pin_sub_u64(cc0v, (u64)__ldg(cc0lo + n)));
            cc1v = wg_pin_bar_u64(wg_pin_sub_u64(cc1v, (u64)__ldg(cc1lo + n)));
          }
          u64 rr2 = wg_pin_add_u64(acc64[e], cc1v);
          rr2 = wg_pin_bar_u64(wg_pin_add_u64(rr2, cc1v));
          rr2 = wg_pin_bar_u64(wg_pin_add_u64(rr2, cc0v));
          const u64 mdiff = wg_pin_bar_u64(wg_pin_sub_u64(rho, s_buf[2 * jj + cc_i]));
          vpair[cc_i] = (long long)wg_pin_add_u64(rr2, mdiff);
        }
        z1_2[(long long)rowA * N2 + (na >> 1)] =
            make_ulonglong2((u64)vpair[0], (u64)vpair[1]);
      }
    }
  }
}

template <int NT, int BLK_K, int STAGES, int WGS, bool CG, int KP, int CAUSAL,
          class RNG>
__global__ void __launch_bounds__(128 * WGS)
wgmma_tc_ps_kernel(const int8_t* A, const int8_t* B, const int64_t* cconst,
                   int64_t* z0, int M, int N, int gemmK, int NL, int LVLS,
                   long long bsA, long long bsB, long long bsC, int bsCC,
                   int G, int Gk, int yrep, u64 fseed_,
                   const int64_t* __restrict__ starts,
                   const int64_t* __restrict__ seedp, int seed_idx) {
  MaskBlock<RNG> mblk;
  const u64 fseed = seedp ? (u64)seedp[seed_idx] : fseed_;
  using Tile = wgl::WgTile<64 * WGS, NT, BLK_K, STAGES, WGS, CG>;
  constexpr int TM = 64 * WGS;
  constexpr int PRE = wgl::wg_pre<STAGES, WGS, KP>();
  constexpr bool WAR2 = (WGS == 2 && KP == 0);
  static_assert(wgl::wg_ring_ok<STAGES, WGS, KP>(), "illegal ring geometry");

  extern __shared__ __align__(1024) int8_t smem_base[];
  int8_t* smem = smem_base + wg_mask_bytes<RNG>();
  const int tid = threadIdx.x;
  const int cta_n = blockIdx.x;
  const int cta_m = blockIdx.y;
  const long long bi = blockIdx.z;
  const long long hh = bi / G;
  const long long gg = bi - hh * G;
  const long long bj = hh * Gk + (int)gg / yrep;

  const int64_t* ccb = cconst + bj * (long long)bsCC;
  const int64_t* cclo = nullptr;
  const long long fbase = bi * bsC;

  const int lda = NL * gemmK;
  const int ldb = LVLS * gemmK;
  const int g = gemmK / BLK_K;

  int geff = g;
  int glo = 0;
  if constexpr (CAUSAL == 2) {
    long long ke = (long long)(gemmK - M) + (long long)(cta_m + 1) * TM;
    if (ke > gemmK) ke = gemmK;
    int ge = (int)((ke + BLK_K - 1) / BLK_K);
    geff = ge < 1 ? 1 : (ge > g ? g : ge);
    if (starts != nullptr) {
      long long lo = starts[bi];
      const long long bmin = (long long)(gemmK - M) + (long long)cta_m * TM;
      if (lo > bmin) lo = bmin;
      if (lo < 0) lo = 0;
      glo = (int)(lo >> 7);
      if (glo >= geff) glo = geff - 1;
      if (glo < 0) glo = 0;
    }
    ccb = cconst + (bj * (long long)(g + 1) + geff) * (long long)bsCC;
    cclo = cconst + (bj * (long long)(g + 1) + glo) * (long long)bsCC;
  }

  Tensor sA = make_tensor(make_smem_ptr(smem), Tile::sA_layout());
  Tensor sB = make_tensor(make_smem_ptr(smem + Tile::kSmemA), Tile::sB_layout());

  auto mma = Tile::mma();
  ThrMMA thr = mma.get_slice(tid);
  Tensor tCrA = thr.make_fragment_A(thr.partition_A(sA));
  Tensor tCrB = thr.make_fragment_B(thr.partition_B(sB));
  Tensor acc = partition_fragment_C(mma, Shape<Int<TM>, Int<NT>>{});
  constexpr int kAcc = decltype(size(acc))::value;
  Tensor cD = make_identity_tensor(Shape<Int<TM>, Int<NT>>{});
  Tensor tCcD = thr.partition_C(cD);

  auto cpy = Tile::cpy();
  ThrCopy tca = cpy.get_slice(tid);
  Tensor tAsA = tca.partition_D(as_position_independent_swizzle_tensor(sA));
  Tensor tBsB = tca.partition_D(as_position_independent_swizzle_tensor(sB));

  auto layA3 = tCrA(_, _, _, 0).layout();
  auto layB3 = tCrB(_, _, _, 0).layout();
  auto itA_base = tCrA(_, _, _, 0).data();
  auto itB_base = tCrB(_, _, _, 0).data();
  constexpr uint32_t stepA = (uint32_t)TM * BLK_K / 16;
  constexpr uint32_t stepB = (uint32_t)NT * BLK_K / 16;
  auto itA = itA_base;
  auto itB = itB_base;

  const int8_t* Abase = A + bi * bsA + (long long)(cta_m * TM) * lda;
  const int8_t* Bbase = B + bj * bsB + (long long)(cta_n * NT) * ldb;

  int pt = NL - 1, pp = 0, pk = glo, w = 0, r = 0;
  int pi = 0;   // limb of A (CAUSAL == 2)
  CUTE_UNROLL
  for (int s = 0; s < PRE; ++s) {
    if constexpr (CAUSAL == 2) {
      wgl::wg_stage_copy<TM, BLK_K>(cpy, tca, Abase, lda, pi * g + pk, tAsA,
                                    w);
      wgl::wg_stage_copy<NT, BLK_K>(cpy, tca, Bbase, ldb,
                                    (LVLS - 1 - pt + pi) * g + pk, tBsB, w);
      cp_async_fence();
      wg_cursor_advance_c<1>(pt, pp, pi, pk, glo, geff);
    } else {
      wgl::wg_stage_copy<TM, BLK_K>(cpy, tca, Abase, lda, pk, tAsA, w);
      wgl::wg_stage_copy<NT, BLK_K>(cpy, tca, Bbase, ldb,
                                    (LVLS - 1 - pt) * g + pk, tBsB, w);
      cp_async_fence();
      wgl::wg_cursor_advance<1>(pt, pp, pk, g);
    }
    w = (w + 1 == STAGES) ? 0 : w + 1;
  }

  u64 acc64[kAcc];
  CUTE_UNROLL
  for (int e = 0; e < kAcc; ++e) acc64[e] = 0ull;

  for (int t = NL - 1; t >= 0; --t) {
    const int ntiles = (t + 1) * (geff - glo);
    clear(acc);
    for (int kt = 0; kt < ntiles; ++kt) {
      if constexpr (WAR2) __syncthreads();   // WAR across warpgroups
      if constexpr (CAUSAL == 2) {
        wgl::wg_stage_copy<TM, BLK_K>(cpy, tca, Abase, lda, pi * g + pk, tAsA,
                                      w);
        wgl::wg_stage_copy<NT, BLK_K>(cpy, tca, Bbase, ldb,
                                      (LVLS - 1 - pt + pi) * g + pk, tBsB, w);
        cp_async_fence();
        wg_cursor_advance_c<1>(pt, pp, pi, pk, glo, geff);
      } else {
        wgl::wg_stage_copy<TM, BLK_K>(cpy, tca, Abase, lda, pk, tAsA, w);
        wgl::wg_stage_copy<NT, BLK_K>(cpy, tca, Bbase, ldb,
                                      (LVLS - 1 - pt) * g + pk, tBsB, w);
        cp_async_fence();
        wgl::wg_cursor_advance<1>(pt, pp, pk, g);
      }
      w = (w + 1 == STAGES) ? 0 : w + 1;

      wgl::wg_ring_wait<PRE>();
      warpgroup_fence_operand(acc);
      warpgroup_arrive();
      {
        Tensor tArA = make_tensor(itA, layA3);
        Tensor tBrB = make_tensor(itB, layB3);
        CUTE_UNROLL
        for (int kk = 0; kk < size<2>(tCrA); ++kk)
          cute::gemm(mma, tArA(_, _, kk), tBrB(_, _, kk), acc);
      }
      warpgroup_commit_batch();
      warpgroup_wait<KP>();
      warpgroup_fence_operand(acc);
      if (r + 1 == STAGES) {
        r = 0; itA = itA_base; itB = itB_base;
      } else {
        ++r; itA = itA + stepA; itB = itB + stepB;
      }
    }
    if constexpr (KP > 0) {
      warpgroup_wait<0>();
      warpgroup_fence_operand(acc);
    }

    CUTE_UNROLL
    for (int e = 0; e < kAcc; ++e)
      acc64[e] = (acc64[e] << 8) + (u64)(long long)(int)acc(e);
  }
  cp_async_wait<0>();

  static_assert(kAcc % 16 == 0, "packed WGMMA epilogue expects kAcc % 16 == 0");

  const long long N2 = (long long)(N >> 1);
  ulonglong2* const z0_2 = reinterpret_cast<ulonglong2*>(z0 + fbase);

  CUTE_UNROLL
  for (int g = 0; g < kAcc; g += 16) {
    CUTE_UNROLL
    for (int rh = 0; rh < 2; ++rh) {
      const int e0 = g + 2 * rh;
      const int rowA = cta_m * TM + get<0>(tCcD(e0));
      const int nA = cta_n * NT + get<1>(tCcD(e0));
      if (rowA >= M) continue;

      u64 s_buf[8];
      if (nA < N) {
        wg_packed_draw8<RNG>(mblk, fseed, wg_packed_s_blk8_key_rng<RNG>(fbase, rowA, nA, N), s_buf);
      } else {
        #pragma unroll
        for (int u = 0; u < 8; ++u) s_buf[u] = 0ull;
      }
      const long long row2_off = (long long)rowA * N2;
      CUTE_UNROLL
      for (int jj = 0; jj < 4; ++jj) {
        const int ea = g + 4 * jj + 2 * rh;
        const int na = cta_n * NT + get<1>(tCcD(ea));
        if (na + 1 >= N) continue;
        u64 v0p[2];
        CUTE_UNROLL
        for (int cc_i = 0; cc_i < 2; ++cc_i) {
          const int e = ea + cc_i;
          const int n = na + cc_i;
          u64 cc = (u64)__ldg(ccb + n);
          if constexpr (CAUSAL == 2) {
            cc = wg_pin_bar_u64(wg_pin_sub_u64(cc, (u64)__ldg(cclo + n)));
          }
          const u64 rr = wg_pin_bar_u64(wg_pin_add_u64(acc64[e], cc));
          v0p[cc_i] = wg_pin_add_u64(rr, s_buf[2 * jj + cc_i]);
        }
        z0_2[row2_off + (na >> 1)] = make_ulonglong2(v0p[0], v0p[1]);
      }
    }
  }
}

struct WgPsZ1Args {
  const int8_t *A0, *A1, *B0, *B1;
  const int64_t *cc0p, *cc1p;
  int64_t* z1;
  long long entries;
  int M, N, gemmK;
  long long bsA, bsB, bsC;
  int bsCC, G, Gk, yrep;
  u64 fseed;
  int causal = 0;
  const int64_t* starts = nullptr;
  const int64_t* seedp = nullptr;
  int seed_idx = 0;
};

struct WgPsGenArgs {
  const int8_t *A, *B;
  const int64_t* cconst;
  int64_t* z0;
  long long entries;
  int M, N, gemmK;
  long long bsA, bsB, bsC;
  int bsCC, G, Gk, yrep;
  u64 fseed;
  int causal = 0;
  const int64_t* starts = nullptr;
  const int64_t* seedp = nullptr;
  int seed_idx = 0;
};

template <int STAGES, int KP, int CAUSAL, class RNG>
static bool wg_ws_z1_launch(const WgPsZ1Args& a, cudaStream_t stream) {
  constexpr int WGS = 2;
  using Tile = wgl::WgTile<64 * WGS, WG_NT, WG_BLK_K, STAGES, WGS, true>;
  constexpr int smem_sz =
      Tile::smem_bytes() + wgl::wg_ws_bar_bytes<STAGES>();
  constexpr int mask_sz = wg_mask_bytes<RNG>();
  static_assert(smem_sz + mask_sz <= 232448,
                "ws stage budget exceeds per-SM smem");
  static const bool smem_ok = wgl::wg_set_smem(
      wgmma_tc_hpcz1_ws_kernel<WG_NT, WG_BLK_K, STAGES, WGS, true, KP, CAUSAL,
                               RNG>,
      smem_sz + mask_sz);
  if (!smem_ok) return false;
  dim3 grid((unsigned)(a.N / WG_NT), (unsigned)(a.M / (64 * WGS)),
            (unsigned)a.entries);
  wgmma_tc_hpcz1_ws_kernel<WG_NT, WG_BLK_K, STAGES, WGS, true, KP, CAUSAL, RNG>
      <<<grid, 128 * (WGS + 1), smem_sz + mask_sz, stream>>>(
          a.A0, a.A1, a.B0, a.B1, a.cc0p, a.cc1p, a.z1, a.M, a.N, a.gemmK, 8, 8,
          a.bsA, a.bsB, a.bsC, a.bsCC, a.G, a.Gk, a.yrep, a.fseed, a.starts,
          a.seedp, a.seed_idx);
  return true;
}

template <int NT, int STAGES, int WGS, bool CG, int KP, int CAUSAL, class RNG>
static bool wg_ps_gen_launch(const WgPsGenArgs& a, cudaStream_t stream) {
  using Tile = wgl::WgTile<64 * WGS, NT, WG_BLK_K, STAGES, WGS, CG>;
  constexpr int smem_sz = Tile::smem_bytes();
  constexpr int mask_sz = wg_mask_bytes<RNG>();
  static_assert(2 * (smem_sz + mask_sz + 1024) <= 233472, "fewer than two thread blocks per SM");
  static const bool smem_ok = wgl::wg_set_smem(
      wgmma_tc_ps_kernel<NT, WG_BLK_K, STAGES, WGS, CG, KP, CAUSAL, RNG>,
      smem_sz + mask_sz);
  if (!smem_ok) return false;
  dim3 grid((unsigned)(a.N / NT), (unsigned)(a.M / (64 * WGS)),
            (unsigned)a.entries);
  wgmma_tc_ps_kernel<NT, WG_BLK_K, STAGES, WGS, CG, KP, CAUSAL, RNG>
      <<<grid, 128 * WGS, smem_sz + mask_sz, stream>>>(
          a.A, a.B, a.cconst, a.z0, a.M, a.N, a.gemmK, 8, 8, a.bsA, a.bsB,
          a.bsC, a.bsCC, a.G, a.Gk, a.yrep, a.fseed, a.starts, a.seedp,
          a.seed_idx);
  return true;
}

static __global__ void pb_cc_prefix_scan_kernel(i64* pfx0, i64* pfx1,
                                                long long rows, int N,
                                                int gK) {
  const long long stride = (long long)gridDim.x * blockDim.x;
  for (long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
       r < rows; r += stride) {
    const long long bj = r / N;
    const int n = (int)(r - bj * N);
    const long long base = bj * (long long)(gK + 1) * N + n;
    u64 a0 = 0, a1 = 0;
    pfx0[base] = 0;
    pfx1[base] = 0;
    for (int kt = 1; kt <= gK; ++kt) {
      a0 += (u64)pfx0[base + (long long)kt * N];
      a1 += (u64)pfx1[base + (long long)kt * N];
      pfx0[base + (long long)kt * N] = (i64)a0;
      pfx1[base + (long long)kt * N] = (i64)a1;
    }
  }
}

template <class RNG>
static bool wg_launch_z1_general(const WgPsZ1Args& a, cudaStream_t stream) {
  if (a.causal == 2) return wg_ws_z1_launch<5, 0, 2, RNG>(a, stream);
  if (a.causal == 0 && a.M % 128 == 0) return wg_ws_z1_launch<5, 0, 0, RNG>(a, stream);
  return false;
}

template <class RNG>
static bool wg_launch_z0_general(const WgPsGenArgs& a, cudaStream_t stream) {
  if (a.causal == 2) return wg_ps_gen_launch<64, 4, 2, true, 0, 2, RNG>(a, stream);
  if (a.causal == 0 && a.M % 128 == 0) return wg_ps_gen_launch<64, 4, 2, true, 0, 0, RNG>(a, stream);
  return false;
}

bool bmm_tc_wgmma_packed_general_qk_pipeline(
    const int64_t* x, const int64_t* y, int64_t* dcc, int8_t* dAL,
    int8_t* dBL, int64_t* z, long long h, long long G, long long Gk,
    long long M, long long K, long long N, int yrep,
    unsigned long long seed_r, unsigned long long seed_s,
    const int64_t* seedp, int seed_idx, int causal,
    const int64_t* starts) {
  if ((causal != 0 && causal != 2) || M % 128 != 0) return false;
  const long long entries = h * G;
  const long long groups = h * Gk;
  const long long nx = entries * M * K;
  const long long ny = groups * N * K;
  const long long nz = entries * M * N;
  const long long rowsB = groups * N;
  const int threads_a = 256;
  const int K8 = (int)(K >> 3);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

  int8_t* aL0 = dAL;
  int8_t* aL1 = dAL + entries * M * (long long)(8 * K);
  int8_t* bL0 = dBL;
  int8_t* bL1 = dBL + rowsB * (long long)(8 * K);

  int64_t* cc0 = dcc;
  const int gK = (int)(K / 128);
  int64_t* cc1 = dcc + ((causal == 2) ? groups * (long long)(gK + 1) * N : rowsB);
  const long long total8 = entries * M * (long long)K8;
  pb_prep_a_hpc_kernel_vec<<<pb_blocks(total8, threads_a), threads_a, 0, stream>>>(
      x, x + nx, aL0, aL1, total8, (int)K);

  if (causal == 2) {
    const unsigned pfx_blocks = (unsigned)((rowsB * (long long)gK + 7) / 8);
    MASKEDML_MASK_DISPATCH(MASKEDML_MASK_LAUNCH(
        pb_prep_b_hpc_pfx_packed_kernel, RNGSEL, pfx_blocks, 128, stream,
        y, y + ny, bL0, bL1, cc0, cc1, seed_r, rowsB, (int)K, (int)N, gK,
        seedp, seed_idx));
    pb_cc_prefix_scan_kernel<<<pb_blocks(rowsB, threads_a), threads_a, 0, stream>>>(
        cc0, cc1, rowsB, (int)N, gK);
  } else {
    const unsigned row8_blocks = (unsigned)((rowsB + 7) / 8);
    MASKEDML_MASK_DISPATCH((
        pb_prep_b_hpc_packed_kernel<RNGSEL>
            <<<row8_blocks, 128, mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
                y, y + ny, bL0, bL1, cc0, cc1, seed_r, rowsB, (int)K,
                seedp, seed_idx)));
  }

  const long long bsA = M * 8 * K;
  const long long bsB = N * 8 * K;
  WgPsZ1Args za{};
  za.A0 = aL0; za.A1 = aL1; za.B0 = bL0; za.B1 = bL1;
  za.cc0p = cc0; za.cc1p = cc1; za.z1 = z + nz; za.entries = entries;
  za.M = (int)M; za.N = (int)N; za.gemmK = (int)K;
  za.bsA = bsA; za.bsB = bsB; za.bsC = M * N; za.bsCC = (int)N;
  za.G = (int)G; za.Gk = (int)Gk; za.yrep = yrep; za.fseed = seed_s;
  za.causal = causal; za.starts = starts;
  za.seedp = seedp; za.seed_idx = seed_idx + 1;
  bool z1_ok = false;
  MASKEDML_MASK_DISPATCH((z1_ok = wg_launch_z1_general<RNGSEL>(za, stream)));
  if (!z1_ok) return false;

  WgPsGenArgs ga{};
  ga.A = aL0; ga.B = bL0; ga.cconst = cc0;
  ga.z0 = z; ga.entries = entries;
  ga.M = (int)M; ga.N = (int)N; ga.gemmK = (int)K;
  ga.bsA = bsA; ga.bsB = bsB; ga.bsC = M * N; ga.bsCC = (int)N;
  ga.G = (int)G; ga.Gk = (int)Gk; ga.yrep = yrep; ga.fseed = seed_s;
  ga.causal = causal; ga.starts = starts;
  ga.seedp = seedp; ga.seed_idx = seed_idx + 1;
  bool z0_ok = false;
  MASKEDML_MASK_DISPATCH((z0_ok = wg_launch_z0_general<RNGSEL>(ga, stream)));
  return z0_ok;
}

bool bmm_tc_wgmma_packed_general_pv_pipeline(
    const int64_t* x, const int64_t* v, int64_t* dV, int64_t* dcc,
    int8_t* dAL, int8_t* dBL, int64_t* z, long long h, long long G,
    long long Gk, long long M, long long K, long long N, int yrep,
    unsigned long long seed_r, unsigned long long seed_s,
    const int64_t* seedp, int seed_idx, int causal,
    const int64_t* starts) {
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  dim3 grid((unsigned)((N + 31) / 32), (unsigned)((K + 31) / 32),
            (unsigned)(2 * h * Gk));
  dim3 block(32, 32, 1);
  pb_transpose64_kernel<<<grid, block, 0, stream>>>(v, dV, (int)K, (int)N);
  return bmm_tc_wgmma_packed_general_qk_pipeline(
      x, dV, dcc, dAL, dBL, z, h, G, Gk, M, K, N, yrep, seed_r,
      seed_s, seedp, seed_idx, causal, starts);
}

void bmm_tc_wgmma_packed_general_set_root(const unsigned int* rk) {
  MASKEDML_AES_ROOT_INSTALL(rk);
}
