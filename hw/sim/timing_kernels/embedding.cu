// Token embedding, a product with one-hot rows whose result has only 16 or 24 bits: software kernels and kernel with 64-bit limb accumulation
#include <cutlass/cutlass.h>
#include <cutlass/numeric_types.h>
#include <cutlass/gemm/gemm.h>
#include <cutlass/gemm/threadblock/default_mma.h>
#include <cutlass/arch/memory_sm80.h>
#include "llm_sw_common.cuh"
#include "limb_accumulation.cuh"

namespace limb {
using namespace llmsw;

// Software kernel with the CUTLASS tile Cfg. A: NL limbs, B: LVLS limbs, K cut into parts whose sums meet in Cacc
template <int TBm, int TBn, int TBk, int WPm, int WPn, int Stages>
struct Tile {
  using TB = cutlass::gemm::GemmShape<TBm, TBn, TBk>;
  using WP = cutlass::gemm::GemmShape<WPm, WPn, TBk>;
  using Mma = typename cutlass::gemm::threadblock::DefaultMma<int8_t, cutlass::layout::RowMajor, 16, int8_t, cutlass::layout::ColumnMajor, 16, int32_t, cutlass::layout::RowMajor,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, TB, WP, cutlass::gemm::GemmShape<16, 8, 32>, Stages, cutlass::arch::OpMultiplyAddSaturate>::ThreadblockMma;
  static const int kThreads = Mma::WarpCount::kCount * 32;
};
struct Args { const int8_t *A, *B; int M, K, N, NL, LVLS; };

template <typename Cfg>
__global__ void __launch_bounds__(Cfg::kThreads)
embed_cutlass_kernel(Args p, u64* Cacc, int splits) {
  using Mma = typename Cfg::Mma;
  using TB = typename Cfg::TB;
  using WP = typename Cfg::WP;
  extern __shared__ char smem[];
  typename Mma::SharedStorage& shared_storage = *reinterpret_cast<typename Mma::SharedStorage*>(smem);
  const int cta_n = static_cast<int>(blockIdx.x), cta_m = static_cast<int>(blockIdx.y), slice = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid / 32, lane = tid % 32;
  const int ktiles = (p.K + TB::kK - 1) / TB::kK;
  const int per = (ktiles + splits - 1) / splits;
  const int tile0 = slice * per;
  if (tile0 >= ktiles) return;
  const int tile1 = min(tile0 + per, ktiles);
  const int k0 = tile0 * TB::kK;
  const int k1 = min(tile1 * TB::kK, p.K);
  const int gemm_k_iterations = tile1 - tile0;
  typename Mma::IteratorA::Params params_A{cutlass::layout::RowMajor(p.K)};
  typename Mma::IteratorB::Params params_B{cutlass::layout::ColumnMajor(p.K)};
  cutlass::MatrixCoord tb_offset_A{cta_m * TB::kM, k0};
  cutlass::MatrixCoord tb_offset_B{k0, cta_n * TB::kN};
  constexpr int kAcc = Mma::FragmentC::kElements;
  u64 acc64[kAcc];
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < kAcc; ++i) acc64[i] = 0ull;
  typename Mma::FragmentC accum;
  for (int t = p.NL - 1; t >= 0; --t) {
    accum.clear();
    for (int lvl = 0; lvl < p.LVLS; ++lvl) {
      const int limb = t - lvl;
      if (limb < 0 || limb >= p.NL) continue;
      typename Mma::IteratorA iterator_A(params_A, const_cast<int8_t*>(p.A) + static_cast<long long>(limb) * p.M * p.K, {p.M, k1}, tid, tb_offset_A);
      typename Mma::IteratorB iterator_B(params_B, const_cast<int8_t*>(p.B) + static_cast<long long>(lvl) * p.N * p.K, {k1, p.N}, tid, tb_offset_B);
      Mma mma(shared_storage, tid, warp_id, lane);
      mma(gemm_k_iterations, accum, iterator_A, iterator_B, accum);
      cutlass::arch::cp_async_wait<0>();
      __syncthreads();
    }
    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < kAcc; ++e)
      acc64[e] = (acc64[e] << 8) + static_cast<u64>(static_cast<long long>(accum[e]));
  }
  constexpr int IterM = WP::kM / 16;
  constexpr int IterN = WP::kN / 8;
  const int warp_m = warp_id % Mma::WarpCount::kM;
  const int warp_n = warp_id / Mma::WarpCount::kM;
  const int row0 = cta_m * TB::kM + warp_m * WP::kM + (lane >> 2);
  const int col0 = cta_n * TB::kN + warp_n * WP::kN + (lane & 3) * 2;
  CUTLASS_PRAGMA_UNROLL
  for (int ni = 0; ni < IterN; ++ni) {
    CUTLASS_PRAGMA_UNROLL
    for (int q = 0; q < 2; ++q) {
      const int n = col0 + ni * 8 + q;
      if (n >= p.N) continue;
      CUTLASS_PRAGMA_UNROLL
      for (int mi = 0; mi < IterM; ++mi) {
        const int fbase = (ni * IterM + mi) * 4;
        CUTLASS_PRAGMA_UNROLL
        for (int h = 0; h < 2; ++h) {
          const int row = row0 + mi * 16 + h * 8;
          if (row < p.M)
            atomicAdd(&Cacc[static_cast<long long>(row) * p.N + n], acc64[fbase + 2 * h + q]);
        }
      }
    }
  }
}

// Software kernel with warpgroup MMAs and 128 output columns per block
__device__ __forceinline__ u64 sext64(u32 v) { return static_cast<u64>(static_cast<int64_t>(static_cast<int32_t>(v))); }

__device__ __forceinline__ void cp_async_16b_zfill(void* smem_dst, const void* gmem_src, bool pred) {
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  const int src_sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(saddr), "l"(gmem_src), "r"(src_sz));
}

__device__ __forceinline__ uint64_t make_desc_sw64(const void* smem_ptr) {
  cute::GmmaDescriptor d;
  d.desc_ = 0;
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  d.bitfield.start_address_ = static_cast<uint16_t>((addr >> 4) & 0x3FFF);
  d.bitfield.leading_byte_offset_ = 1;
  d.bitfield.stride_byte_offset_ = 32;
  d.bitfield.base_offset_ = 0;
  d.bitfield.layout_type_ = static_cast<uint8_t>(cute::SM90::GMMA::LayoutType::B64);
  return d.desc_;
}

template <class T>
__device__ __forceinline__ void load_a_limb(const T* __restrict__ row0, const T* __restrict__ row1, int k_base, int t, u32 (&dst)[4]) {
  const int k0 = k_base + (t << 2);
  dst[0] = *reinterpret_cast<const u32*>(row0 + k0);
  dst[1] = *reinterpret_cast<const u32*>(row1 + k0);
  dst[2] = *reinterpret_cast<const u32*>(row0 + k0 + 16);
  dst[3] = *reinterpret_cast<const u32*>(row1 + k0 + 16);
}

__device__ __forceinline__ void wgmma128_s8s8(u32* d, const u32 (&a)[4], uint64_t db) {
  cute::SM90::GMMA::MMA_64x128x32_S32S8S8_RS_TN::fma(a[0], a[1], a[2], a[3], db, LIMB_D8(0), LIMB_D8(8), LIMB_D8(16), LIMB_D8(24), LIMB_D8(32), LIMB_D8(40), LIMB_D8(48), LIMB_D8(56), ScaleOut::One);
}

template <int NL, int LVLS>
__global__ void __launch_bounds__(128, 1)
embed_wgmma_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    u64* __restrict__ Cacc,
    int M, int K, int N, int splits) {
  constexpr int NT = 128, WGS = 1;
  constexpr int BLK_K = 64;
  constexpr int NREGS = NT / 2;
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
  const int k_blks = K >> 6;
  const int blks_per_sp = (k_blks + splits - 1) / splits;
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
    constexpr int vecs_per_lvl = static_cast<int>(LVL_BYTES >> 4);
    constexpr int total_vecs = LVLS * vecs_per_lvl;
    const long long k_off = static_cast<long long>(kb_abs) << 6;
    #pragma unroll 4
    for (int v = tid; v < total_vecs; v += nthreads) {
      const int lvl    = v / vecs_per_lvl;
      const int in_lvl = v - lvl * vecs_per_lvl;
      const int r      = in_lvl >> 2;
      const int c16    = in_lvl & 3;
      const int gn     = n0 + r;
      const bool pred  = (gn < N);
      const int safe_n = pred ? gn : 0;
      const int8_t* src = B + (static_cast<long long>(lvl) * N + safe_n) * K + k_off + (c16 << 4);
      const int smem_off = (r << 6) | ((c16 ^ ((r >> 1) & 3)) << 4);
      cp_async_16b_zfill(dst_st + static_cast<size_t>(lvl) * LVL_BYTES + smem_off, src, pred);
    }
  };
  load_sB(0, kb_beg);
  cp_async_commit();
  if (1 < n_steps) load_sB(1, kb_beg + 1);
  cp_async_commit();
  u32 S[NL][NREGS];
  #pragma unroll
  for (int d = 0; d < NL; ++d) {
    #pragma unroll
    for (int r = 0; r < NREGS; ++r) S[d][r] = 0u;
  }
  for (int step = 0; step < n_steps; ++step) {
    const int st = step & 3;
    cp_async_wait<1>();
    __syncthreads();
    if (step + 2 < n_steps) load_sB((step + 2) & 3, kb_beg + step + 2);
    cp_async_commit();
    const int8_t* sB_cur = sB_base + static_cast<size_t>(st) * STAGE_BYTES;
    const uint64_t db0_base = make_desc_sw64(sB_cur);
    const uint64_t db1_base = make_desc_sw64(sB_cur + LVL_BYTES);
    const uint64_t db2_base = (LVLS == 3) ? make_desc_sw64(sB_cur + 2ULL * LVL_BYTES) : 0ULL;
    #pragma unroll 1
    for (int ks = 0; ks < 2; ++ks) {
      const uint32_t k_sub_bytes = static_cast<uint32_t>(ks << 5);
      const uint64_t db0 = desc_add_bytes(db0_base, k_sub_bytes);
      const uint64_t db1 = desc_add_bytes(db1_base, k_sub_bytes);
      const uint64_t db2 = (LVLS == 3) ? desc_add_bytes(db2_base, k_sub_bytes) : 0ULL;
      const int k_abs = ((kb_beg + step) << 6) + (ks << 5);
      u32 rA[NL][4];
      #pragma unroll
      for (int i = 0; i < NL; ++i) {
        load_a_limb(a_row0 + i * plane_a, a_row1 + i * plane_a, k_abs, t, rA[i]);
        fence_rA(rA[i]);
      }
      #pragma unroll
      for (int d = 0; d < NL; ++d) fence_regs(S[d]);
      wg_arrive();
      wgmma128_s8s8(S[0], rA[0], db0);
      wgmma128_s8s8(S[1], rA[0], db1);
      if constexpr (NL == 3 && LVLS == 3) wgmma128_s8s8(S[2], rA[0], db2);
      wg_commit();
      wg_arrive();
      wgmma128_s8s8(S[1], rA[1], db0);
      if constexpr (NL == 3) wgmma128_s8s8(S[2], rA[1], db1);
      wg_commit();
      if constexpr (NL == 3) {
        wg_arrive();
        wgmma128_s8s8(S[2], rA[2], db0);
        wg_commit();
      }
      wg_wait<0>();
      #pragma unroll
      for (int d = 0; d < NL; ++d) fence_regs(S[d]);
    }
  }
  cp_async_wait<0>();
  auto fold_ring = [&](int r) -> u64 {
    if constexpr (NL == 2) {
      return sext64(S[0][r]) + (sext64(S[1][r]) << 8);
    } else {
      return sext64(S[0][r]) + (sext64(S[1][r]) << 8) + (sext64(S[2][r]) << 16);
    }
  };
  if (m_r0 < M) {
    u64* c_r0 = Cacc + static_cast<long long>(m_r0) * N;
    #pragma unroll
    for (int c = 0; c < NT / 8; ++c) {
      const int col0 = n0 + (c << 3) + (t << 1);
      if (col0 < N)     atomicAdd(c_r0 + col0,     fold_ring(c * 4 + 0));
      if (col0 + 1 < N) atomicAdd(c_r0 + col0 + 1, fold_ring(c * 4 + 1));
    }
  }
  if (m_r1 < M) {
    u64* c_r1 = Cacc + static_cast<long long>(m_r1) * N;
    #pragma unroll
    for (int c = 0; c < NT / 8; ++c) {
      const int col0 = n0 + (c << 3) + (t << 1);
      if (col0 < N)     atomicAdd(c_r1 + col0,     fold_ring(c * 4 + 2));
      if (col0 + 1 < N) atomicAdd(c_r1 + col0 + 1, fold_ring(c * 4 + 3));
    }
  }
}

// Moves the sums to C, adds the correction of the centred limbs of A, clears the sums
__global__ void finalize_kernel(int64_t* __restrict__ C, const int64_t* __restrict__ cconst, u64* __restrict__ Cacc, int M, int N, int zor) {
const long long total = static_cast<long long>(M) * N;
  for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<long long>(gridDim.x) * blockDim.x) {
    const int n = static_cast<int>(idx % N);
    const u64 cc = cconst ? static_cast<u64>(__ldg(cconst + n)) : 0ull;
    const u64 v = Cacc[idx];
    if (zor) Cacc[idx] = 0ull;
    C[idx] = static_cast<int64_t>(v + cc);
  }
}

// Kernel with limb accumulation: tiles of 64 x NT outputs, steps of 64 columns of K, A in registers, B in a ring of four steps in shared memory
template <int NL, int LVLS, int NT>
__global__ void LIMB_LAUNCH_BOUNDS(128, NT == 128 ? 2 : NT == 64 ? 3 : 4)
embed_limb_kernel(
    const uint8_t* __restrict__ A_u8,
    const int8_t* __restrict__ W_pack,
    u64* __restrict__ Cacc,
    int M, int K, int N, int splits) {
  constexpr int WGS = 1, NB = NT / 32, NREGS = NT / 2, BRICK_BYTES = LVLS * 1024;
  constexpr uint32_t HALF_BYTES = static_cast<uint32_t>(LVLS) * NB * 1024u, STAGE_BYTES = 2u * HALF_BYTES;
  extern __shared__ __align__(1024) int8_t sB_base[];
  const int tid = static_cast<int>(threadIdx.x), wg = tid >> 7, ltid = tid & 127;
  const int warp = ltid >> 5, lane = ltid & 31, g = lane >> 2, t = lane & 3;
  const int cta_m = static_cast<int>(blockIdx.x), nt = static_cast<int>(blockIdx.y), sp = static_cast<int>(blockIdx.z), n0 = nt * NT;
  const int k_tiles = K >> 5, k_steps = K >> 6, steps_per_sp = (k_steps + splits - 1) / splits;
  const int ks_beg = sp * steps_per_sp;
  int ks_end = ks_beg + steps_per_sp;
  if (ks_end > k_steps) ks_end = k_steps;
  if (ks_beg >= ks_end) return;
  const int n_steps = ks_end - ks_beg;
  const int m_r0 = cta_m * (64 * WGS) + (wg << 6) + (warp << 4) + g;
  const int m_r1 = m_r0 + 8;
  const int safe_m0 = (m_r0 < M) ? m_r0 : (M - 1);
  const int safe_m1 = (m_r1 < M) ? m_r1 : (M - 1);
  const long long plane_a = static_cast<long long>(M) * K;
  const uint8_t* a_row0 = A_u8 + static_cast<long long>(safe_m0) * K;
  const uint8_t* a_row1 = A_u8 + static_cast<long long>(safe_m1) * K;
  auto load_sB = [&](int st_idx, int ks_abs) {
    int8_t* dst = sB_base + static_cast<size_t>(st_idx) * STAGE_BYTES;
    constexpr int nthreads = 128 * WGS;
    constexpr int total_vecs = static_cast<int>(STAGE_BYTES >> 4);
    #pragma unroll 4
    for (int v = tid; v < total_vecs; v += nthreads) {
      const int byte_off = v << 4;
      const int half = byte_off / static_cast<int>(HALF_BYTES), in_h = byte_off - half * static_cast<int>(HALF_BYTES);
      const int brick_idx = in_h >> 10, lvl = brick_idx / NB, b = brick_idx - lvl * NB, in_b = in_h & 1023;
      const int8_t* src = W_pack
          + (static_cast<size_t>(nt * NB + b) * k_tiles + 2 * ks_abs + half) * BRICK_BYTES
          + static_cast<size_t>(lvl) * 1024ULL + in_b;
      cp_async_16b_uncond(dst + byte_off, src);
    }
  };
  auto load_A = [&](int ks_abs, u32 (&dst)[NL][2][4]) {
    #pragma unroll
    for (int i = 0; i < NL; ++i) {
      load_a_limb(a_row0 + i * plane_a, a_row1 + i * plane_a, ks_abs << 6, t, dst[i][0]);
      load_a_limb(a_row0 + i * plane_a, a_row1 + i * plane_a, (ks_abs << 6) + 32, t, dst[i][1]);
    }
  };
  load_sB(0, ks_beg);
  cp_async_commit();
  if (1 < n_steps) load_sB(1, ks_beg + 1);
  cp_async_commit();
  u32 acc_lo[NREGS], acc_hi[NREGS];
  #pragma unroll
  for (int r = 0; r < NREGS; ++r) acc_lo[r] = 0u;
  init_high_words(acc_hi);
  u32 rA_cur[NL][2][4], rA_nxt[NL][2][4];
  load_A(ks_beg, rA_cur);
  for (int step = 0; step < n_steps; ++step) {
    const int st = step & 3;
    cp_async_wait<1>();
    __syncthreads();
    if (step + 2 < n_steps) load_sB((step + 2) & 3, ks_beg + step + 2);
    cp_async_commit();
    const uint64_t db = make_desc_sw32(sB_base + static_cast<size_t>(st) * STAGE_BYTES);
    #pragma unroll
    for (int i = 0; i < NL; ++i) { fence_rA(rA_cur[i][0]); fence_rA(rA_cur[i][1]); }
    fence_regs(acc_lo);
    wg_arrive();
    #pragma unroll
    for (int i = 0; i < NL; ++i) {
      #pragma unroll
      for (int j = 0; j < LVLS; ++j)
        if (i + j < NL)
          mma64_rs<NT>(acc_lo, acc_hi, i + j, rA_cur[i][0], rA_cur[i][1], db + ((j * NB * 1024u) >> 4), db + ((HALF_BYTES + j * NB * 1024u) >> 4));
    }
    wg_commit();
    if (step + 1 < n_steps) load_A(ks_beg + step + 1, rA_nxt);
    #pragma unroll
    for (int r = 0; r < NREGS; ++r) keep(acc_hi[r]);
    wg_wait<0>();
    fence_regs(acc_lo);
    if (step + 1 < n_steps) {
      #pragma unroll
      for (int i = 0; i < NL; ++i) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) { rA_cur[i][0][q] = rA_nxt[i][0][q]; rA_cur[i][1][q] = rA_nxt[i][1][q]; }
      }
    }
  }
  cp_async_wait<0>();
  if (m_r0 < M) {
    u64* c_r0 = Cacc + static_cast<long long>(m_r0) * N + n0 + (t << 1);
    #pragma unroll
    for (int c = 0; c < NT / 8; ++c) {
      const int co = c << 3;
      atomicAdd(c_r0 + co,     (static_cast<u64>(acc_hi[c * 4 + 0]) << 32) | acc_lo[c * 4 + 0]);
      atomicAdd(c_r0 + co + 1, (static_cast<u64>(acc_hi[c * 4 + 1]) << 32) | acc_lo[c * 4 + 1]);
    }
  }
  if (m_r1 < M) {
    u64* c_r1 = Cacc + static_cast<long long>(m_r1) * N + n0 + (t << 1);
    #pragma unroll
    for (int c = 0; c < NT / 8; ++c) {
      const int co = c << 3;
      atomicAdd(c_r1 + co,     (static_cast<u64>(acc_hi[c * 4 + 2]) << 32) | acc_lo[c * 4 + 2]);
      atomicAdd(c_r1 + co + 1, (static_cast<u64>(acc_hi[c * 4 + 3]) << 32) | acc_lo[c * 4 + 3]);
    }
  }
}

// B in tiles of 32 columns of K and 32 outputs
__global__ void __launch_bounds__(256)
pack_kernel(const int8_t* __restrict__ B_cat, int8_t* __restrict__ W_pack,
                 int N, int K, int lvls) {
  const int k_tiles = K >> 5;
  const long long total = static_cast<long long>(lvls) * N * K;
  for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<long long>(gridDim.x) * blockDim.x) {
    const int k = static_cast<int>(idx % K);
    const long long rem = idx / K;
    const int n = static_cast<int>(rem % N);
    const int lvl = static_cast<int>(rem / N);
    const int nt = n >> 5, nl = n & 31;
    const int kt = k >> 5, kl = k & 31;
    const size_t dst = ((static_cast<size_t>(nt) * k_tiles + kt) * lvls + lvl) * 1024ULL
                       + swiz32_byte_off(nl, kl);
    W_pack[dst] = B_cat[idx];
  }
}

// Limbs of random numbers: A as unsigned bytes and centred at 0
__global__ void fill_a(uint8_t* A_u8, int8_t* A_s8, long long n) {
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<long long>(gridDim.x) * blockDim.x) {
    const uint8_t b = static_cast<uint8_t>((static_cast<u64>(i) * 0x9E3779B97F4A7C15ULL) >> 56);
    A_u8[i] = b; A_s8[i] = static_cast<int8_t>(static_cast<int>(b) - 128);
  }
}
__global__ void fill_b(int8_t* B, long long n) {
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<long long>(gridDim.x) * blockDim.x)
    B[i] = static_cast<int8_t>(static_cast<int>((static_cast<u64>(i) * 0xBF58476D1CE4E5B9ULL) >> 57) - 64);
}
__global__ void correction_kernel(const int8_t* B, int64_t* cconst, int N, int K, int lvls) {
  const int n = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (n >= N) return;
  u64 sum = 0;
  for (int j = 0; j < lvls; ++j)
    for (int k = 0; k < K; ++k) sum += static_cast<u64>(static_cast<int64_t>(B[(static_cast<long long>(j) * N + n) * K + k])) << (8 * j);
  cconst[n] = static_cast<int64_t>(sum * 0x8080808080808080ULL);
}

template <class F> void set_smem(F* kernel, size_t bytes) { check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes))); }

template <class Cfg>
void cutlass_product(const Args& p, u64* Cacc, int splits) {
  static const int smem = (set_smem(embed_cutlass_kernel<Cfg>, sizeof(typename Cfg::Mma::SharedStorage)), static_cast<int>(sizeof(typename Cfg::Mma::SharedStorage)));
  embed_cutlass_kernel<Cfg><<<dim3((p.N + Cfg::TB::kN - 1) / Cfg::TB::kN, (p.M + Cfg::TB::kM - 1) / Cfg::TB::kM, splits), Cfg::kThreads, smem>>>(p, Cacc, splits);
}
template <int NL, int LVLS>
void wgmma_product(const Args& p, u64* Cacc, int splits) {
  static const int smem = (set_smem(embed_wgmma_kernel<NL, LVLS>, 4 * LVLS * 128 * 64), 4 * LVLS * 128 * 64);
  embed_wgmma_kernel<NL, LVLS><<<dim3((p.M + 63) / 64, (p.N + 127) / 128, splits), 128, smem>>>(p.A, p.B, Cacc, p.M, p.K, p.N, splits);
}
template <int NL, int LVLS, int NT>
void limb_product(const uint8_t* A, const int8_t* packed, u64* Cacc, const Args& p, int splits) {
  static const int smem = (set_smem(embed_limb_kernel<NL, LVLS, NT>, 4 * LVLS * (NT / 32) * 2048), 4 * LVLS * (NT / 32) * 2048);
  embed_limb_kernel<NL, LVLS, NT><<<dim3((p.M + 63) / 64, p.N / NT, splits), 128, smem>>>(A, packed, Cacc, p.M, p.K, p.N, splits);
}

using Tile128x192 = Tile<128, 192, 128, 64, 48, 3>;
using Tile16x64 = Tile<16, 64, 128, 16, 32, 3>;
using Tile64x32 = Tile<64, 32, 128, 32, 32, 3>;

// NT: output columns per block of the limb kernel; splits: number of parts of K
template <int NL, int LVLS, int NT, class Software>
void run(const char* model, int M, int K, int N, const char* tile, Software software_product, int splits) {
  Buffer<uint8_t> A(static_cast<size_t>(NL) * M * K);
  Buffer<int8_t> A_centred(static_cast<size_t>(NL) * M * K), B(static_cast<size_t>(LVLS) * N * K), packed(static_cast<size_t>(LVLS) * N * K);
  Buffer<int64_t> cconst(N), C(static_cast<size_t>(M) * N), C_limb(static_cast<size_t>(M) * N);
  Buffer<u64> sums(static_cast<size_t>(M) * N);
  const Args p{A_centred, B, M, K, N, NL, LVLS};
  fill_a<<<512, 256>>>(A, A_centred, static_cast<long long>(NL) * M * K);
  fill_b<<<512, 256>>>(B, static_cast<long long>(LVLS) * N * K);
  correction_kernel<<<(N + 255) / 256, 256>>>(B, cconst, N, K, LVLS);
  pack_kernel<<<256, 256>>>(B, packed, N, K, LVLS);
  check(cudaMemset(sums, 0, sizeof(u64) * M * N));
  const int blocks = std::min(4096, (M * N + 255) / 256);
  auto software = [&] { software_product(p, sums); finalize_kernel<<<blocks, 256>>>(C, cconst, sums, M, N, 1); };
  auto limbs = [&] { limb_product<NL, LVLS, NT>(A, packed, sums, p, splits); finalize_kernel<<<blocks, 256>>>(C_limb, nullptr, sums, M, N, 1); };
  const int pairs = NL == 2 ? 3 : LVLS == 2 ? 5 : 6;
#if EXACT
  software(); limbs();
  printf("%s,%d,%d,%d,%d: %d of %d outputs differ\n", model, M, K, N, pairs, different(C, C_limb, static_cast<long long>(M) * N, 0, 0, (1ULL << (8 * NL)) - 1), M * N);
#else
  const auto us = median_us({software, limbs}, 5, 20);
  printf("%s,%d,%d,%d,%d,%s,%.3f,%.3f\n", model, M, K, N, pairs, tile, us[0], us[1]);
#endif
  fflush(stdout);
}
}  // namespace limb

int main() {
  using namespace limb;
  auto cutlass_tile = [](auto cfg, int splits) { return [=](const Args& p, u64* sums) { cutlass_product<decltype(cfg)>(p, sums, splits); }; };
  if (!EXACT) puts("model,rows,K,columns,limb_pairs,software_tile,software,latc");
  run<2, 2, 128>("Llama-3-8B", 256, 32768, 4096, "64x128x64", [](const Args& p, u64* sums) { wgmma_product<2, 2>(p, sums, 2); }, 2);
  run<2, 2, 128>("Llama-3-8B", 512, 32768, 4096, "128x192x128", cutlass_tile(Tile128x192{}, 2), 2);
  run<3, 2, 128>("Qwen3-14B", 256, 32768, 5120, "64x128x64", [](const Args& p, u64* sums) { wgmma_product<3, 2>(p, sums, 8); }, 8);
  run<3, 2, 128>("Qwen3-14B", 512, 32768, 5120, "128x192x128", cutlass_tile(Tile128x192{}, 2), 4);
  run<3, 3, 32>("Qwen3-14B", 256, 32768, 64, "16x64x128", cutlass_tile(Tile16x64{}, 32), 32);
  run<3, 3, 32>("Qwen3-14B", 512, 32768, 32, "64x32x128", cutlass_tile(Tile64x32{}, 16), 16);
  run<3, 2, 128>("BERT-Base", 256, 30528, 768, "64x128x64", [](const Args& p, u64* sums) { wgmma_product<3, 2>(p, sums, 8); }, 8);
  run<3, 3, 32>("BERT-Base", 256, 30528, 64, "16x64x128", cutlass_tile(Tile16x64{}, 32), 32);
}
