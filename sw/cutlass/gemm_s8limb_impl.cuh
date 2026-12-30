// 64-bit GEMM from products of 8-bit limbs on Tensor Cores, with truncation
#pragma once
#include <cstdint>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_types.h>
#include <cutlass/gemm/threadblock/default_mma.h>
#include <cutlass/arch/memory_sm80.h>

#include <stdexcept>

#include "gemm_int.h"

#include <c10/cuda/CUDAStream.h>

#include "trunc_ts.cuh"
#include "aes_root.cuh"

#undef MASKEDML_MASK_DISPATCH
#define MASKEDML_MASK_DISPATCH(BODY) do { using RNGSEL = GemmMaskRng; BODY; } while (0)

#include "mask_stream.cuh"

namespace GEMM_MASK_NAMESPACE {
using ts::u64;
using ts::ts_biased_pair;

template <class RNG> struct s8_one_word_ts {
  static const bool value = !mask_is_nodraw<RNG>::value;
};
template <class RNG> __device__ __forceinline__ unsigned int s8_ts1_word(RNG* st) {
  if constexpr (mask_is_hwfifo<RNG>::value) return 0u;
  else return curand(st);
}
template <class RNG>
__device__ __forceinline__ void s8_ts1(RNG* st, unsigned int w, u64 x0, u64 x1, int k, u64* q0, u64* q1) {
  if constexpr (mask_is_hwfifo<RNG>::value) ts::ts1_biased_st(st, x0, x1, k, q0, q1);
  else ts::ts1_biased(w, x0, x1, k, q0, q1);
}
template <class RNG>
__host__ __device__ __forceinline__ bool s8_ts1_ok(int log2_div) {
  return s8_one_word_ts<RNG>::value && log2_div >= 1 && log2_div <= ts::TS1_MAX_K;
}

template <class RNG>
__host__ __device__ static constexpr int gemm_mask_bytes() {
  return mask_smem<RNG>::words * (int)sizeof(unsigned int);
}

static inline int gemm_mask_bytes_now() {
  int b = 0;
  MASKEDML_MASK_DISPATCH((b = gemm_mask_bytes<RNGSEL>()));
  return b;
}

#ifdef MASKEDML_MASKED_BMM
#define MASKEDML_S8_EXACT_KERNEL bmm_tc_s8limb_exact_kernel
#else
#define MASKEDML_S8_EXACT_KERNEL gemm_s8limb_exact_kernel
#endif

template <int TBm, int TBn, int TBk, int WPm, int WPn, int NStages>
struct GemmS8LimbCfgT {
  using TB = cutlass::gemm::GemmShape<TBm, TBn, TBk>;
  using WP = cutlass::gemm::GemmShape<WPm, WPn, TBk>;
  using INST = cutlass::gemm::GemmShape<16, 8, 32>;
  static const int Stages = NStages;
  using DefaultMmaT = typename cutlass::gemm::threadblock::DefaultMma<
      int8_t, cutlass::layout::RowMajor, 16,
      int8_t, cutlass::layout::ColumnMajor, 16,
      int32_t, cutlass::layout::RowMajor,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      TB, WP, INST, NStages,
      cutlass::arch::OpMultiplyAddSaturate>;
  using Mma = typename DefaultMmaT::ThreadblockMma;
  static const int kThreads = Mma::WarpCount::kCount * 32;
};

using GemmS8LimbFusedCfg = GemmS8LimbCfgT<64, 64, 64, 32, 32, 4>;

__device__ __forceinline__ void s8_tile_of_cta(const GemmS8LimbExactParams &p,
                                               int &cta_n, int &cta_m) {
  if (p.ntiles_n) {
    const int t = p.tile_base + (int)blockIdx.x;
    cta_m = t / p.ntiles_n;
    cta_n = t - cta_m * p.ntiles_n;
  } else {
    cta_n = (int)blockIdx.x;
    cta_m = (int)blockIdx.y;
  }
}

#ifdef MASKEDML_MASKED_BMM
template <class RNG>
static __device__ __forceinline__ unsigned long long
s8b_philox64(const MaskBlock<RNG>& mblk,
             unsigned long long seed, unsigned long long e) {
  RNG st;
  mask_init(&st, mblk, seed, e, 0);
  unsigned long long lo = curand(&st);
  unsigned long long hi = curand(&st);
  return (hi << 32) | lo;
}

template <class RNG> struct s8b_thread_stream {
  static const bool value = s8_one_word_ts<RNG>::value && !mask_is_hwfifo<RNG>::value;
};

template <class RNG>
static __device__ __forceinline__ unsigned long long
s8b_mask_rho(const MaskBlock<RNG>& mblk,
             const GemmS8LimbExactParams &p, long long fbase, int row0,
             int col0) {
    return s8b_philox64(
        mblk, p.fseed,
        (p.fadd ? 0xC000000000000000ull : 0x8000000000000000ull) +
            (unsigned long long)(fbase + (long long)row0 * p.N + col0));
}

template <class RNG>
static __device__ __forceinline__ int
s8b_mask_u(const MaskBlock<RNG>& mblk,
           const GemmS8LimbExactParams &p, long long fbase, int row0, int col0,
           int t) {
    const unsigned int r = (unsigned int)s8b_philox64(
        mblk, p.fseed,
        0x4000000000000000ull +
            (unsigned long long)(((fbase + (long long)row0 * p.N + col0) << 3) +
                                 t));
    if (8 * t + 32 >= 64)
        return (int)r;
    const int np = (t + 1 < p.LVLS) ? (t + 1) : p.LVLS;
    const long long R = 2147483648LL - (long long)np * (long long)p.K * 16256LL;
    if (R <= 0)
        return 0;
    return (int)((long long)(((unsigned long long)r *
                              (unsigned long long)(2 * R)) >>
                             32) -
                 R);
}

static __device__ __forceinline__ unsigned long long
s8b_pin_bar_u64(unsigned long long x) {
  unsigned int xl = static_cast<unsigned int>(x);
  unsigned int xh = static_cast<unsigned int>(x >> 32);
  unsigned int rl, rh;
  asm volatile("prmt.b32 %0, %2, 0, 0x3210;\n\tprmt.b32 %1, %3, 0, 0x3210;"
               : "=r"(rl), "=r"(rh) : "r"(xl), "r"(xh));
  return (static_cast<unsigned long long>(rh) << 32) | static_cast<unsigned long long>(rl);
}

static __device__ __forceinline__ unsigned long long
s8b_opaque_sub(unsigned long long a, unsigned long long b) {
  unsigned long long r;
  asm volatile("sub.u64 %0, %1, %2;" : "=l"(r) : "l"(a), "l"(b));
  return s8b_pin_bar_u64(r);
}

static __device__ __forceinline__ unsigned long long
s8b_opaque_add(unsigned long long a, unsigned long long b) {
  unsigned long long r;
  asm volatile("add.u64 %0, %1, %2;" : "=l"(r) : "l"(a), "l"(b));
  return s8b_pin_bar_u64(r);
}
#endif

template <typename Cfg, class RNG, bool TS3 = false>
__global__ void __launch_bounds__(Cfg::kThreads)
MASKEDML_S8_EXACT_KERNEL(GemmS8LimbExactParams p) {
  MaskBlock<RNG> mblk;
#ifdef MASKEDML_MASKED_BMM
  if (p.fseedp) p.fseed = (unsigned long long)p.fseedp[p.fseed_idx];
#endif

  using Mma = typename Cfg::Mma;
  using TB = typename Cfg::TB;
  using WP = typename Cfg::WP;

  extern __shared__ char smem_buf_base[];
  char* smem_buf = (char*)((char*)smem_buf_base + gemm_mask_bytes<RNG>());
  typename Mma::SharedStorage &shared_storage =
      *reinterpret_cast<typename Mma::SharedStorage *>(smem_buf);

  int cta_n, cta_m;
  s8_tile_of_cta(p, cta_n, cta_m);
#ifdef MASKEDML_MASKED_BMM
  long long s8b_fbase = 0;
  if (p.bh) {
    const long long bi = (long long)blockIdx.z * p.bg + (int)blockIdx.y;
    const long long bj = (long long)blockIdx.z * (p.bg >> p.bshift) +
                         ((int)blockIdx.y >> p.bshift);
    s8b_fbase = bi * p.bsC;
    p.A += bi * p.bsA;
    p.B += bj * p.bsB;
    p.C += bi * p.bsC;
    p.cconst += bj * p.bsCC;
#ifdef MASKEDML_MASKED_BMM
    if (p.cconst2) p.cconst2 += bj * p.bsCC;
#endif
    if (p.res) p.res += bi * p.bsC;
    if (p.pre_add) p.pre_add += bi * p.bsC;
  }
#endif
  const int tid = threadIdx.x;
  const int warp_id = tid / 32;
  const int lane = tid % 32;

  const int gemm_k_iterations = (p.K + TB::kK - 1) / TB::kK;

  const int lda = p.akcat ? p.NL * p.K : p.K;
  const int ldb = p.bkcat ? p.LVLS * p.K : p.K;
  typename Mma::IteratorA::Params params_A{cutlass::layout::RowMajor(lda)};
  typename Mma::IteratorB::Params params_B{cutlass::layout::ColumnMajor(ldb)};

  cutlass::MatrixCoord tb_offset_A{cta_m * TB::kM, 0};
  cutlass::MatrixCoord tb_offset_B{0, cta_n * TB::kN};

  constexpr int kAcc = Mma::FragmentC::kElements;
  unsigned long long acc64[kAcc];
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < kAcc; ++i) acc64[i] = 0ull;

  typename Mma::FragmentC accum;

  const bool merged = p.akcat && p.bkcat && TB::kK >= 128;

#ifdef MASKEDML_MASKED_BMM
  const int mrow0 = cta_m * TB::kM +
                    (warp_id % Mma::WarpCount::kM) * WP::kM + (lane >> 2);
  const int mcol0 = cta_n * TB::kN +
                    (warp_id / Mma::WarpCount::kM) * WP::kN + (lane & 3) * 2;
  const unsigned long long rho =
      p.fz0 ? s8b_mask_rho(mblk, p, s8b_fbase, mrow0, mcol0) : 0ull;
#else
  const unsigned long long rho = 0ull;
#endif

  for (int t = p.NL - 1; t >= 0; --t) {
#ifdef MASKEDML_MASKED_BMM
    if (p.fmask) {
      const int uu = s8b_mask_u(mblk, p, s8b_fbase, mrow0, mcol0, t);
      CUTLASS_PRAGMA_UNROLL
      for (int e = 0; e < kAcc; ++e) accum[e] = uu;
    } else
#endif
    accum.clear();
    if (merged) {
      const int lo = t - p.LVLS + 1 > 0 ? t - p.LVLS + 1 : 0;
      const int np = t - lo + 1;              // products on this diagonal
      const int kext = np * p.K;
      typename Mma::IteratorA iterator_A(
          params_A, const_cast<int8_t *>(p.A) + (long long)lo * p.K,
          {p.M, kext}, tid, tb_offset_A);
      typename Mma::IteratorB iterator_B(
          params_B,
          const_cast<int8_t *>(p.B) + (long long)(p.LVLS - 1 - (t - lo)) * p.K,
          {kext, p.N}, tid, tb_offset_B);

      Mma mma(shared_storage, tid, warp_id, lane);
      mma((kext + TB::kK - 1) / TB::kK, accum, iterator_A, iterator_B, accum);

      cutlass::arch::cp_async_wait<0>();
      __syncthreads();
    } else {
      for (int lvl = 0; lvl < p.LVLS; ++lvl) {
        const int limb = t - lvl;
        if (limb < 0 || limb >= p.NL) continue;
        typename Mma::IteratorA iterator_A(
            params_A,
            const_cast<int8_t *>(p.A) +
                (p.akcat ? (long long)limb * p.K : (long long)limb * p.M * p.K),
            {p.M, p.K}, tid, tb_offset_A);
        typename Mma::IteratorB iterator_B(
            params_B,
            const_cast<int8_t *>(p.B) +
                (p.bkcat ? (long long)(p.LVLS - 1 - lvl) * p.K
                         : (long long)lvl * p.N * p.K),
            {p.K, p.N}, tid, tb_offset_B);

        Mma mma(shared_storage, tid, warp_id, lane);
        mma(gemm_k_iterations, accum, iterator_A, iterator_B, accum);

        cutlass::arch::cp_async_wait<0>();
        __syncthreads();
      }
    }

    const unsigned long long inj = (rho << 8) - rho;
#ifdef MASKEDML_MASKED_BMM
    const unsigned long long injm =
        p.fmask ? s8b_opaque_sub(inj, (unsigned long long)(long long)s8b_mask_u(
                                          mblk, p, s8b_fbase, mrow0, mcol0, t))
                : inj;
#else
    const unsigned long long injm = inj;
#endif
    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < kAcc; ++e)
      acc64[e] = (acc64[e] << 8) +
                 ((unsigned long long)(long long)accum[e] + injm);
  }

  constexpr int IterM = WP::kM / 16;
  constexpr int IterN = WP::kN / 8;
  const int warp_m = warp_id % Mma::WarpCount::kM;
  const int warp_n = warp_id / Mma::WarpCount::kM;
  const int row0 = cta_m * TB::kM + warp_m * WP::kM + (lane >> 2);
  const int col0 = cta_n * TB::kN + warp_n * WP::kN + (lane & 3) * 2;

#if !defined(MASKEDML_MASKED_BMM)
  if constexpr (s8_one_word_ts<RNG>::value) {
    if (p.a_perm) {
      if (row0 + 8 < p.M && col0 < p.N) {
        RNG st;
        mask_init(&st, mblk, maskedml_ts1_seed(p),
                  (unsigned long long)(((long long)(row0 >> 4) * 8 + (long long)(row0 & 7)) * p.N + col0), 0);
        CUTLASS_PRAGMA_UNROLL
        for (int ni = 0; ni < IterN; ++ni) {
          CUTLASS_PRAGMA_UNROLL
          for (int q = 0; q < 2; ++q) {
            unsigned int mw[IterM];
            CUTLASS_PRAGMA_UNROLL
            for (int mi = 0; mi < IterM; ++mi) mw[mi] = s8_ts1_word(&st);
            const int n = col0 + ni * 8 + q;
            if (n >= p.N) continue;
            const unsigned long long cc = (unsigned long long)__ldg(p.cconst + n);
            const unsigned long long sc = p.sint ? (unsigned long long)__ldg(p.sint + n) : 1ull;
            CUTLASS_PRAGMA_UNROLL
            for (int mi = 0; mi < IterM; ++mi) {
              const int row = row0 + mi * 16;
              if (row + 8 >= p.M) continue;
              const int fbase = (ni * IterM + mi) * 4;
              unsigned long long r0 = (acc64[fbase + q] + cc) * sc;
              unsigned long long r1 = (acc64[fbase + 2 + q] + cc) * sc;
              if (p.pre_add != nullptr) {
                r0 += (unsigned long long)__ldg(p.pre_add + (long long)row * p.N + n);
                r1 += (unsigned long long)__ldg(p.pre_add + (long long)(row + 8) * p.N + n);
              }
              const long long i0 = ((long long)(row >> 4) * 8 + (long long)(row & 7)) * p.N + n;
              u64 q0, q1;
              s8_ts1(&st, mw[mi], r0, r1, p.log2_div, &q0, &q1);
              if (p.bias != nullptr) q0 += (unsigned long long)__ldg(p.bias + n);
              if (p.res != nullptr) {
                q0 += (unsigned long long)__ldg(p.res + i0);
                q1 += (unsigned long long)__ldg(p.res + i0 + (long long)p.Mhalf * p.N);
              }
              p.C[i0] = (long long)q0;
              p.C[i0 + (long long)p.Mhalf * p.N] = (long long)q1;
            }
          }
        }
      }
      return;
    }
  }
#endif
#if defined(MASKEDML_MASKED_BMM)
  if constexpr (s8b_thread_stream<RNG>::value) {
    if (p.fz0) {
      if (row0 >= p.M || col0 >= p.N) return;
      RNG st;
      mask_init(&st, mblk, p.fseed, (unsigned long long)(s8b_fbase + (long long)row0 * p.N + col0), 0);
      CUTLASS_PRAGMA_UNROLL
      for (int ni = 0; ni < IterN; ++ni) {
        CUTLASS_PRAGMA_UNROLL
        for (int q = 0; q < 2; ++q) {
          const int n = col0 + ni * 8 + q;
          if (n >= p.N) return;
          const unsigned long long cc = (unsigned long long)__ldg(p.cconst + n);
          const unsigned long long cc2 = p.cconst2 ? (unsigned long long)__ldg(p.cconst2 + n) : 0ull;
          const unsigned long long sc = p.sint ? (unsigned long long)__ldg(p.sint + n) : 1ull;
          CUTLASS_PRAGMA_UNROLL
          for (int mi = 0; mi < IterM; ++mi) {
            const int fbase = (ni * IterM + mi) * 4;
            CUTLASS_PRAGMA_UNROLL
            for (int h = 0; h < 2; ++h) {
              const unsigned int rlo = curand(&st);
              const unsigned int rhi = curand(&st);
              const int row = row0 + mi * 16 + h * 8;
              if (row >= p.M) continue;
              const unsigned long long rc = ((unsigned long long)rhi << 32) | rlo;
              unsigned long long r = (s8b_opaque_add(acc64[fbase + 2 * h + q], cc) + cc2) * sc;
              const long long fidx = (long long)row * p.N + n;
              if (p.pre_add != nullptr) r += (unsigned long long)__ldg(p.pre_add + fidx);
              const unsigned long long rcs = p.fadd ? (0ull - rc) : rc;
              const unsigned long long mdiff = s8b_opaque_sub(rho * sc, rcs);
              long long v0 = (long long)(r + mdiff);
              long long v1 = (long long)rc;
              if (p.fcm) {
                v0 = (long long)((unsigned long long)v0 * (unsigned long long)p.fcm);
                v0 = (v0 + ((v0 >> 63) & p.fmask2)) >> p.fk2;
                v1 = (long long)((unsigned long long)v1 * (unsigned long long)p.fcm);
                v1 = (v1 + ((v1 >> 63) & p.fmask2)) >> p.fk2;
              }
              if (p.fz1) p.fz1[s8b_fbase + fidx] = v1;
              p.fz0[s8b_fbase + fidx] = v0;
            }
          }
        }
      }
      return;
    }
  }
#endif
#if defined(MASKEDML_MASKED_BMM)
  const bool aperm = p.a_perm != 0;
#else
  const bool aperm = (!s8_one_word_ts<RNG>::value) && p.a_perm != 0;
#endif

  CUTLASS_PRAGMA_UNROLL
  for (int ni = 0; ni < IterN; ++ni) {
    CUTLASS_PRAGMA_UNROLL
    for (int q = 0; q < 2; ++q) {
      const int n = col0 + ni * 8 + q;
      if (n >= p.N) continue;
      const unsigned long long cc = (unsigned long long)__ldg(p.cconst + n);
#ifdef MASKEDML_MASKED_BMM
      const unsigned long long cc2 =
          p.cconst2 ? (unsigned long long)__ldg(p.cconst2 + n) : 0ull;
#else
      const unsigned long long cc2 = 0ull;
#endif
      const unsigned long long sc =
          p.sint ? (unsigned long long)__ldg(p.sint + n) : 1ull;
      CUTLASS_PRAGMA_UNROLL
      for (int mi = 0; mi < IterM; ++mi) {
        const int fbase = (ni * IterM + mi) * 4;
        long long rpair[2] = {0, 0};
        CUTLASS_PRAGMA_UNROLL
        for (int h = 0; h < 2; ++h) {
          const int row = row0 + mi * 16 + h * 8;
          if (row < p.M) {
#if defined(MASKEDML_MASKED_BMM)
            long long r = (long long)(
                (s8b_opaque_add(acc64[fbase + 2 * h + q], cc) + cc2) * sc);
#else
            long long r =
                (long long)(((acc64[fbase + 2 * h + q] + cc) + cc2) * sc);
#endif
            if (p.pre_add != nullptr)
              r = (long long)((unsigned long long)r +
                              (unsigned long long)__ldg(p.pre_add + (long long)row * p.N + n));
#ifdef MASKEDML_MASKED_BMM
            if (!s8b_thread_stream<RNG>::value && p.fz0) {
              const long long fidx = s8b_fbase + (long long)row * p.N + n;
              const unsigned long long rc =
                  s8b_philox64(mblk, p.fseed, (unsigned long long)fidx);
              const unsigned long long rcs = p.fadd ? (0ull - rc) : rc;
              const unsigned long long mdiff = s8b_opaque_sub(rho * sc, rcs);
              long long v0 = (long long)((unsigned long long)r + mdiff);
              long long v1 = (long long)rc;
              if (p.fcm) {
                v0 = (long long)((unsigned long long)v0 *
                                 (unsigned long long)p.fcm);
                v0 = (v0 + ((v0 >> 63) & p.fmask2)) >> p.fk2;
                v1 = (long long)((unsigned long long)v1 *
                                 (unsigned long long)p.fcm);
                v1 = (v1 + ((v1 >> 63) & p.fmask2)) >> p.fk2;
              }
              if (p.fz1) p.fz1[fidx] = v1;
              p.fz0[fidx] = v0;
            } else {
#endif
            if (aperm) {
              rpair[h] = r;
            } else {
            if (p.bias != nullptr && row < p.Mhalf)
              r = (long long)((unsigned long long)r +
                              (unsigned long long)__ldg(p.bias + n));
            if (p.res != nullptr)
              r = (long long)((unsigned long long)r +
                              (unsigned long long)__ldg(p.res + (long long)row * p.N + n));
            p.C[(long long)row * p.N + n] = r;
            }
#ifdef MASKEDML_MASKED_BMM
            }
#endif
          }
        }
        if (aperm) {
          const int row = row0 + mi * 16;
          if (row + 8 < p.M) {
            const long long g0 = (long long)(row >> 4) * 8 + (long long)(row & 7);
            const long long i0 = g0 * p.N + n;
            long long q0, q1;
            ts_biased_pair<RNG>(mblk, maskedml_ts1_seed(p), (unsigned long long)i0,
                                (unsigned long long)rpair[0],
                                (unsigned long long)rpair[1], p.log2_div, &q0, &q1);
            if (p.bias != nullptr)
              q0 = (long long)((unsigned long long)q0 +
                               (unsigned long long)__ldg(p.bias + n));
            if (p.res != nullptr) {
              q0 = (long long)((unsigned long long)q0 +
                               (unsigned long long)__ldg(p.res + i0));
              q1 = (long long)((unsigned long long)q1 +
                               (unsigned long long)__ldg(p.res + i0 +
                                                         (long long)p.Mhalf * p.N));
            }
            p.C[i0] = q0;
            p.C[i0 + (long long)p.Mhalf * p.N] = q1;
          }
        }
      }
    }
  }
}

template <typename Cfg, class RNG>
static void s8_exact_go(const GemmS8LimbExactParams &p, dim3 grid, dim3 block,
                        cudaStream_t stream) {
  const int smem = int(sizeof(typename Cfg::Mma::SharedStorage))
                 + gemm_mask_bytes<RNG>();
  static bool attr_set = false;
  if (smem >= 48 * 1024 && !attr_set) {
    cudaFuncSetAttribute(MASKEDML_S8_EXACT_KERNEL<Cfg, RNG>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    attr_set = true;
  }
  MASKEDML_S8_EXACT_KERNEL<Cfg, RNG><<<grid, block, smem, stream>>>(p);
}

template <typename Cfg, class RNG>
static void s8_exact_pick(const GemmS8LimbExactParams &p, cudaStream_t stream) {
  s8_exact_go<Cfg, RNG>(p, dim3((p.N + Cfg::TB::kN - 1) / Cfg::TB::kN, (p.M + Cfg::TB::kM - 1) / Cfg::TB::kM, 1),
                        dim3(Cfg::kThreads, 1, 1), stream);
}

template <typename Cfg>
static void launch_s8limb_exact(const GemmS8LimbExactParams &p,
                                cudaStream_t stream) {
  MASKEDML_MASK_DISPATCH((s8_exact_pick<Cfg, RNGSEL>(p, stream)));
}

#ifdef MASKEDML_MASKED_BMM
template <typename Cfg>
static void launch_s8limb_exact_batched(GemmS8LimbExactParams p,
                                        cudaStream_t stream) {
  const int nt = (p.N + Cfg::TB::kN - 1) / Cfg::TB::kN;
  const int mt = (p.M + Cfg::TB::kM - 1) / Cfg::TB::kM;
  p.tile_base = 0;
  p.ntiles_n = nt;
  dim3 grid((unsigned)(mt * nt), (unsigned)p.bg, (unsigned)p.bh);
  dim3 block(Cfg::kThreads, 1, 1);
  MASKEDML_MASK_DISPATCH((s8_exact_go<Cfg, RNGSEL>(p, grid, block, stream)));
}

template <typename Cfg> static inline bool s8_cfg_fits();

// Product of two masked matrices: one of the four products of shares
void cutlass_gemm_s8limb_exact_batched(const int8_t *A, const int8_t *B,
                                       const int64_t *cconst, int64_t *C,
                                       int M, int K, int N,
                                       int bh, int bg, int bshift,
                                       long long bsA, long long bsB,
                                       long long bsCC,
                                       const int64_t *res_acc, int64_t *z0,
                                       unsigned long long zseed, int fadd,
                                       const int64_t *zseedp, int zseed_idx) {
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  GemmS8LimbExactParams p{A, B, cconst, C, M, K, N, 8, 8, 0,
                          nullptr, 0, res_acc, nullptr, nullptr, 0, 0, 1, 1};
  p.fadd = fadd;
  p.bh = bh;
  p.bg = bg > 0 ? bg : 1;
  p.bshift = bshift;
  p.bsA = bsA;
  p.bsB = bsB;
  p.bsC = (long long)M * N;
  p.bsCC = bsCC;
  if (z0) {
    p.fz0 = z0;
    p.fseed = zseed;
    p.fseedp = zseedp;
    p.fseed_idx = zseed_idx;
    p.pre_add = res_acc;
    p.res = nullptr;
  }
  if (s8_cfg_fits<GemmS8LimbCfgT<128, 128, 128, 64, 32, 3>>())
    launch_s8limb_exact_batched<GemmS8LimbCfgT<128, 128, 128, 64, 32, 3>>(p, stream);
  else
    launch_s8limb_exact_batched<GemmS8LimbCfgT<64, 128, 64, 32, 32, 4>>(p, stream);
}
#endif

static inline int s8_smem_optin() {
  static const int v = [] {
    int dev = 0, x = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&x, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    return x;
  }();
  return v;
}

template <typename Cfg>
static inline bool s8_cfg_fits() {
  return int(sizeof(typename Cfg::Mma::SharedStorage)) + gemm_mask_bytes_now()
         <= s8_smem_optin();
}

#ifndef MASKEDML_MASKED_BMM
template <typename Cfg>
__global__ void __launch_bounds__(Cfg::kThreads)
gemm_s8limb_exact_splitk_kernel(GemmS8LimbExactParams p,
                                unsigned long long *Cacc, int splitk) {
  using Mma = typename Cfg::Mma;
  using TB = typename Cfg::TB;
  using WP = typename Cfg::WP;

  extern __shared__ char smem_buf_base[];
  char* smem_buf = (char*)smem_buf_base;
  typename Mma::SharedStorage &shared_storage =
      *reinterpret_cast<typename Mma::SharedStorage *>(smem_buf);

  int cta_n, cta_m;
  s8_tile_of_cta(p, cta_n, cta_m);
  const int slice = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp_id = tid / 32;
  const int lane = tid % 32;

  const int ktiles = (p.K + TB::kK - 1) / TB::kK;
  const int per = (ktiles + splitk - 1) / splitk;
  const int tile0 = slice * per;
  if (tile0 >= ktiles) return;
  const int tile1 = min(tile0 + per, ktiles);
  const int k0 = tile0 * TB::kK;
  const int k1 = min(tile1 * TB::kK, p.K);
  const int gemm_k_iterations = tile1 - tile0;

  const int lda = p.akcat ? p.NL * p.K : p.K;
  const int ldb = p.bkcat ? p.LVLS * p.K : p.K;
  typename Mma::IteratorA::Params params_A{cutlass::layout::RowMajor(lda)};
  typename Mma::IteratorB::Params params_B{cutlass::layout::ColumnMajor(ldb)};

  cutlass::MatrixCoord tb_offset_A{cta_m * TB::kM, k0};
  cutlass::MatrixCoord tb_offset_B{k0, cta_n * TB::kN};

  constexpr int kAcc = Mma::FragmentC::kElements;
  unsigned long long acc64[kAcc];
  CUTLASS_PRAGMA_UNROLL
  for (int i = 0; i < kAcc; ++i) acc64[i] = 0ull;

  typename Mma::FragmentC accum;

  for (int t = p.NL - 1; t >= 0; --t) {
    accum.clear();
    for (int lvl = 0; lvl < p.LVLS; ++lvl) {
      const int limb = t - lvl;
      if (limb < 0 || limb >= p.NL) continue;
      typename Mma::IteratorA iterator_A(
          params_A,
          const_cast<int8_t *>(p.A) +
              (p.akcat ? (long long)limb * p.K : (long long)limb * p.M * p.K),
          {p.M, k1}, tid, tb_offset_A);
      typename Mma::IteratorB iterator_B(
          params_B,
          const_cast<int8_t *>(p.B) +
              (p.bkcat ? (long long)(p.LVLS - 1 - lvl) * p.K
                       : (long long)lvl * p.N * p.K),
          {k1, p.N}, tid, tb_offset_B);

      Mma mma(shared_storage, tid, warp_id, lane);
      mma(gemm_k_iterations, accum, iterator_A, iterator_B, accum);

      cutlass::arch::cp_async_wait<0>();
      __syncthreads();
    }

    CUTLASS_PRAGMA_UNROLL
    for (int e = 0; e < kAcc; ++e)
      acc64[e] = (acc64[e] << 8) + (unsigned long long)(long long)accum[e];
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
            atomicAdd(&Cacc[(long long)row * p.N + n], acc64[fbase + 2 * h + q]);
        }
      }
    }
  }
}

template <class RNG>
__device__ __forceinline__ unsigned int s8_fin_word(const MaskBlock<RNG>& mblk, const GemmS8LimbExactParams& p, long long lanes) {
  if constexpr (s8_one_word_ts<RNG>::value && !mask_is_hwfifo<RNG>::value) {
    __shared__ unsigned int s_mw[mask_fill_words<RNG, 1, 256>::value];
    const long long left = lanes - (long long)blockIdx.x * 256;
    mask_cta_fill<RNG, 1, 256>(s_mw, mblk, maskedml_ts1_seed(p), (u64)blockIdx.x, left < 256 ? (int)left : 256);
    return s_mw[threadIdx.x];
  }
  return 0u;
}
template <class RNG>
__device__ __forceinline__ void s8_fin_ts1(const MaskBlock<RNG>& mblk, const GemmS8LimbExactParams& p, long long idx, unsigned int mw,
                                           u64 x0, u64 x1, u64* q0, u64* q1) {
  if constexpr (mask_is_hwfifo<RNG>::value) {
    RNG st;
    mask_init(&st, mblk, maskedml_ts1_seed(p), (u64)idx, 0);
    ts::ts1_biased_st(&st, x0, x1, p.log2_div, q0, q1);
  } else {
    ts::ts1_biased(mw, x0, x1, p.log2_div, q0, q1);
  }
}

template <class RNG>
__global__ void gemm_s8limb_exact_finalize_kernel(GemmS8LimbExactParams p,
                                                  unsigned long long *Cacc,
                                                  int zor) {
  MaskBlock<RNG> mblk;
  const bool pair = (p.ts1_pair != 0 && p.log2_div != 0);
  const long long stride = (long long)p.Mhalf * p.N;
  const long long lanes = pair ? stride : (long long)p.M * p.N;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const bool one_word = pair && s8_ts1_ok<RNG>(p.log2_div);
  const unsigned int mw = one_word ? s8_fin_word<RNG>(mblk, p, lanes) : 0u;
  if (idx >= lanes) return;
  const int n = (int)(idx % p.N);
  const int row = (int)(idx / p.N);
  const bool aperm = pair && p.a_perm != 0;
  const long long src0 =
      aperm ? ((long long)((row / 8) * 16 + (row % 8)) * p.N + n) : idx;
  const long long sstep = aperm ? 8ll * (long long)p.N : stride;
  const unsigned long long cc = (unsigned long long)__ldg(p.cconst + n);
  const unsigned long long sc =
      p.sint ? (unsigned long long)__ldg(p.sint + n) : 1ull;
  long long rr[2];
  const int nk = pair ? 2 : 1;
  for (int k = 0; k < nk; ++k) {
    const long long id = src0 + (long long)k * sstep;
    long long r = (long long)((Cacc[id] + cc) * sc);
    if (zor) Cacc[id] = 0ull;
    if (p.pre_add != nullptr)
      r = (long long)((unsigned long long)r +
                      (unsigned long long)__ldg(p.pre_add + id));
    rr[k] = r;
  }
  if (one_word) {
    u64 q0, q1;
    s8_fin_ts1<RNG>(mblk, p, idx, mw, (u64)rr[0], (u64)rr[1], &q0, &q1);
    rr[0] = (long long)q0;
    rr[1] = (long long)q1;
  } else if (pair) {
    long long q0, q1;
    ts_biased_pair<RNG>(mblk, maskedml_ts1_seed(p), (u64)idx, (u64)rr[0], (u64)rr[1],
                        p.log2_div, &q0, &q1);
    rr[0] = q0;
    rr[1] = q1;
  }
  for (int k = 0; k < nk; ++k) {
    const long long id = idx + (long long)k * stride;
    const bool share0 = pair ? (k == 0) : (row < p.Mhalf);
    long long r = rr[k];
    if (p.bias != nullptr && share0)
      r = (long long)((unsigned long long)r +
                      (unsigned long long)__ldg(p.bias + n));
    if (p.res != nullptr)
      r = (long long)((unsigned long long)r +
                      (unsigned long long)__ldg(p.res + id));
    p.C[id] = r;
  }
}

template <class RNG>
__global__ void gemm_s8limb_exact_finalize_scatter_kernel(
    GemmS8LimbExactParams p, unsigned long long *Cacc, int zor,
    const int64_t *cmap, int n_valid, long long ldc) {
  MaskBlock<RNG> mblk;
  const bool pair = (p.ts1_pair != 0 && p.log2_div != 0);
  const long long stride = (long long)p.Mhalf * p.N;
  const long long lanes = pair ? stride : (long long)p.M * p.N;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const bool one_word = pair && s8_ts1_ok<RNG>(p.log2_div);
  const unsigned int mw = one_word ? s8_fin_word<RNG>(mblk, p, lanes) : 0u;
  if (idx >= lanes) return;
  const int n = (int)(idx % p.N);
  const int row = (int)(idx / p.N);
  const bool aperm = pair && p.a_perm != 0;
  const long long src0 =
      aperm ? ((long long)((row / 8) * 16 + (row % 8)) * p.N + n) : idx;
  const long long sstep = aperm ? 8ll * (long long)p.N : stride;
  const unsigned long long cc = (unsigned long long)__ldg(p.cconst + n);
  const unsigned long long sc =
      p.sint ? (unsigned long long)__ldg(p.sint + n) : 1ull;
  long long rr[2];
  const int nk = pair ? 2 : 1;
  for (int k = 0; k < nk; ++k) {
    const long long id = src0 + (long long)k * sstep;
    long long r = (long long)((Cacc[id] + cc) * sc);
    if (zor) Cacc[id] = 0ull;
    if (p.pre_add != nullptr)
      r = (long long)((unsigned long long)r +
                      (unsigned long long)__ldg(p.pre_add + id));
    rr[k] = r;
  }
  if (n >= n_valid) return;
  if (one_word) {
    u64 q0, q1;
    s8_fin_ts1<RNG>(mblk, p, idx, mw, (u64)rr[0], (u64)rr[1], &q0, &q1);
    rr[0] = (long long)q0;
    rr[1] = (long long)q1;
  } else if (pair) {
    long long q0, q1;
    ts_biased_pair<RNG>(mblk, maskedml_ts1_seed(p), (u64)idx, (u64)rr[0], (u64)rr[1], p.log2_div,
                        &q0, &q1);
    rr[0] = q0;
    rr[1] = q1;
  }
  const long long col = (long long)__ldg(cmap + n);
  for (int k = 0; k < nk; ++k) {
    const int rw = row + k * p.Mhalf;
    const long long oidx = (long long)rw * ldc + col;
    long long r = rr[k];
    if (p.bias != nullptr && rw < p.Mhalf)
      r = (long long)((unsigned long long)r +
                      (unsigned long long)__ldg(p.bias + col));
    if (p.res != nullptr)
      r = (long long)((unsigned long long)r +
                      (unsigned long long)__ldg(p.res + oidx));
    p.C[oidx] = r;
  }
}

static unsigned long long *s8_splitk_scratch(size_t elems, cudaStream_t stream) {
  static unsigned long long *ptr = nullptr;
  static size_t cap = 0;
  if (elems > cap) {
    cudaFree(ptr);
    ptr = nullptr;
    cap = 0;
    if (cudaMalloc(&ptr, elems * sizeof(unsigned long long)) != cudaSuccess)
      throw std::runtime_error("GEMM: not enough GPU memory for the partial sums");
    cap = elems;
    cudaMemsetAsync(ptr, 0, cap * sizeof(unsigned long long), stream);
  }
  return ptr;
}

static void s8_finalize_launch(const GemmS8LimbExactParams &p,
                               unsigned long long *Cacc, int blocks,
                               cudaStream_t stream) {
  const int threads = 256;
  const int zor = 1;
  MASKEDML_MASK_DISPATCH(
      MASKEDML_MASK_LAUNCH(gemm_s8limb_exact_finalize_kernel, RNGSEL,
                           blocks, threads, stream, p, Cacc, zor));
}

template <typename Cfg>
static void launch_s8limb_exact_splitk(const GemmS8LimbExactParams &p,
                                       int splitk, cudaStream_t stream) {
  const size_t elems = (size_t)p.M * p.N;
  unsigned long long *Cacc = s8_splitk_scratch(elems, stream);
  dim3 grid((p.N + Cfg::TB::kN - 1) / Cfg::TB::kN,
            (p.M + Cfg::TB::kM - 1) / Cfg::TB::kM, splitk);
  dim3 block(Cfg::kThreads, 1, 1);
  int smem = int(sizeof(typename Cfg::Mma::SharedStorage));
  if (smem >= 48 * 1024) {
    cudaFuncSetAttribute(gemm_s8limb_exact_splitk_kernel<Cfg>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  }
  gemm_s8limb_exact_splitk_kernel<Cfg><<<grid, block, smem, stream>>>(
      p, Cacc, splitk);
  const int fthreads = 256;
  const size_t felems = (p.ts1_pair && p.log2_div)
                            ? (size_t)p.Mhalf * p.N : elems;
  const int fblocks = (int)((felems + fthreads - 1) / fthreads);
  s8_finalize_launch(p, Cacc, fblocks, stream);
}

template <typename Cfg>
static void launch_s8limb_exact_scatter(const GemmS8LimbExactParams &p,
                                        int splitk, const int64_t *cmap,
                                        int n_valid, long long ldc,
                                        cudaStream_t stream) {
  const size_t elems = (size_t)p.M * p.N;
  const int zor = 1;
  unsigned long long *Cacc = s8_splitk_scratch(elems, stream);
  dim3 grid((p.N + Cfg::TB::kN - 1) / Cfg::TB::kN,
            (p.M + Cfg::TB::kM - 1) / Cfg::TB::kM, splitk);
  dim3 block(Cfg::kThreads, 1, 1);
  int smem = int(sizeof(typename Cfg::Mma::SharedStorage));
  if (smem >= 48 * 1024) {
    cudaFuncSetAttribute(gemm_s8limb_exact_splitk_kernel<Cfg>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  }
  gemm_s8limb_exact_splitk_kernel<Cfg><<<grid, block, smem, stream>>>(
      p, Cacc, splitk);
  const int fthreads = 256;
  const size_t felems = (p.ts1_pair && p.log2_div)
                            ? (size_t)p.Mhalf * p.N : elems;
  const int fblocks = (int)((felems + fthreads - 1) / fthreads);
  MASKEDML_MASK_DISPATCH(
      MASKEDML_MASK_LAUNCH(gemm_s8limb_exact_finalize_scatter_kernel, RNGSEL,
                           fblocks, fthreads, stream,
                           p, Cacc, zor, cmap, n_valid, ldc));
}

template <typename Cfg, class RNG>
__global__ void gemm_s8limb_exact_tailfin_kernel(GemmS8LimbExactParams p,
                                                 unsigned long long *Cacc,
                                                 int zor) {
  MaskBlock<RNG> mblk;
  using TB = typename Cfg::TB;
  const int t = p.tile_base + (int)blockIdx.x;
  const int cta_m = t / p.ntiles_n, cta_n = t - cta_m * p.ntiles_n;
  const int rbeg = cta_m * TB::kM, cbeg = cta_n * TB::kN;
  if (p.a_perm) {
    const bool one_word = s8_ts1_ok<RNG>(p.log2_div);
    RNG st;
    if constexpr (s8_one_word_ts<RNG>::value) {
      if (one_word)
        mask_init(&st, mblk, maskedml_ts1_seed(p),
                  (1ull << 47) | ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x), 0);
    }
    for (int e = (int)threadIdx.x; e < (TB::kM / 2) * TB::kN;
         e += (int)blockDim.x) {
      const int pr = e / TB::kN, n = cbeg + e % TB::kN;
      const int row = rbeg + (pr / 8) * 16 + (pr % 8);
      if (row + 8 >= p.M || n >= p.N) continue;
      const long long a0 = (long long)row * p.N + n;
      const long long a1 = a0 + 8ll * p.N;
      const unsigned long long cc = (unsigned long long)__ldg(p.cconst + n);
      const unsigned long long sc =
          p.sint ? (unsigned long long)__ldg(p.sint + n) : 1ull;
      long long v0 = (long long)((Cacc[a0] + cc) * sc);
      long long v1 = (long long)((Cacc[a1] + cc) * sc);
      if (zor) { Cacc[a0] = 0ull; Cacc[a1] = 0ull; }
      if (p.pre_add != nullptr) {
        v0 = (long long)((unsigned long long)v0 +
                         (unsigned long long)__ldg(p.pre_add + a0));
        v1 = (long long)((unsigned long long)v1 +
                         (unsigned long long)__ldg(p.pre_add + a1));
      }
      const long long g0 = (long long)(row >> 4) * 8 + (long long)(row & 7);
      const long long o0 = g0 * p.N + n;
      long long q0, q1;
      if (one_word) {
        if constexpr (s8_one_word_ts<RNG>::value) {
          u64 a0, a1;
          ts::ts1_biased_st(&st, (u64)v0, (u64)v1, p.log2_div, &a0, &a1);
          q0 = (long long)a0;
          q1 = (long long)a1;
        }
      } else {
        ts_biased_pair<RNG>(mblk, maskedml_ts1_seed(p), (unsigned long long)o0,
                            (unsigned long long)v0, (unsigned long long)v1,
                            p.log2_div, &q0, &q1);
      }
      if (p.bias != nullptr)
        q0 = (long long)((unsigned long long)q0 +
                         (unsigned long long)__ldg(p.bias + n));
      if (p.res != nullptr) {
        q0 = (long long)((unsigned long long)q0 +
                         (unsigned long long)__ldg(p.res + o0));
        q1 = (long long)((unsigned long long)q1 +
                         (unsigned long long)__ldg(p.res + o0 +
                                                   (long long)p.Mhalf * p.N));
      }
      p.C[o0] = q0;
      p.C[o0 + (long long)p.Mhalf * p.N] = q1;
    }
    return;
  }
  for (int e = (int)threadIdx.x; e < TB::kM * TB::kN; e += (int)blockDim.x) {
    const int row = rbeg + e / TB::kN, n = cbeg + e % TB::kN;
    if (row >= p.M || n >= p.N) continue;
    const long long idx = (long long)row * p.N + n;
    const unsigned long long cc = (unsigned long long)__ldg(p.cconst + n);
    const unsigned long long sc =
        p.sint ? (unsigned long long)__ldg(p.sint + n) : 1ull;
    long long r = (long long)((Cacc[idx] + cc) * sc);
    if (zor) Cacc[idx] = 0ull;
    if (p.pre_add != nullptr)
      r = (long long)((unsigned long long)r +
                      (unsigned long long)__ldg(p.pre_add + idx));
    if (p.bias != nullptr && row < p.Mhalf)
      r = (long long)((unsigned long long)r +
                      (unsigned long long)__ldg(p.bias + n));
    if (p.res != nullptr)
      r = (long long)((unsigned long long)r +
                      (unsigned long long)__ldg(p.res + idx));
    p.C[idx] = r;
  }
}

// Number of thread blocks to fill: one per SM
static int s8_streamk() {
  static const int sm_default = [] {
    int dev = 0, sm = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
    return sm;
  }();
  return sm_default;
}

template <typename Cfg, class RNG>
static void s8_tailfin_launch(const GemmS8LimbExactParams &p,
                              unsigned long long *Cacc, int blocks,
                              cudaStream_t stream) {
  const int zor = 1;
  gemm_s8limb_exact_tailfin_kernel<Cfg, RNG>
      <<<dim3(blocks, 1, 1), 256, gemm_mask_bytes<RNG>(), stream>>>(p, Cacc,
                                                                    zor);
}

template <typename Cfg>
static bool s8_exact_streamk_try(const GemmS8LimbExactParams &p,
                                 cudaStream_t stream) {
  const int P = s8_streamk();
  if (P <= 0) return false;
  const int nt = (p.N + Cfg::TB::kN - 1) / Cfg::TB::kN;
  const int mt = (p.M + Cfg::TB::kM - 1) / Cfg::TB::kM;
  const int T = nt * mt;
  const int r = T % P;
  const int ktiles = (p.K + Cfg::TB::kK - 1) / Cfg::TB::kK;
  if (r == 0 || T < P) return false;
  const int skmax = ktiles < 16 ? ktiles : 16;
  int sk = 1;
  double best = 1.0;
  for (int c = 2; c <= skmax; ++c) {
    const double waves = double((r * c + P - 1) / P) / c;
    const double restart = 1.0 + 2.05 * c / ktiles;
    const double t = waves * restart;
    if (t < best - 1e-9) { best = t; sk = c; }
  }
  if (sk < 2 || best > 0.25) return false;

  dim3 block(Cfg::kThreads, 1, 1);
  const int smem = int(sizeof(typename Cfg::Mma::SharedStorage));
  GemmS8LimbExactParams dp = p;
  const bool aperm_ok = (dp.a_perm != 0 && (Cfg::TB::kM % 16) == 0
                         && (dp.M % 16) == 0 && dp.Mhalf * 2 == dp.M);
  if (!aperm_ok) dp.a_perm = 0;
  if (!aperm_ok) dp.ts1_decline();
  dp.ts1_confirm();
  dp.ntiles_n = nt;
  dp.tile_base = 0;
  if (smem >= 48 * 1024) {
    cudaFuncSetAttribute(gemm_s8limb_exact_splitk_kernel<Cfg>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  }
  MASKEDML_MASK_DISPATCH(
      (s8_exact_go<Cfg, RNGSEL>(dp, dim3(T - r, 1, 1), block, stream)));

  GemmS8LimbExactParams tp = dp;
  tp.tile_base = T - r;
  const size_t elems = (size_t)p.M * p.N;
  unsigned long long *Cacc = s8_splitk_scratch(elems, stream);
  gemm_s8limb_exact_splitk_kernel<Cfg>
      <<<dim3(r, 1, sk), block, smem, stream>>>(tp, Cacc, sk);
  MASKEDML_MASK_DISPATCH(
      (s8_tailfin_launch<Cfg, RNGSEL>(tp, Cacc, r, stream)));
  return true;
}

static int g_s8_splitk_override = -1;

void s8_set_splitk_override(int v) { g_s8_splitk_override = v; }

template <typename Cfg>
static inline void s8_exact_launch(const GemmS8LimbExactParams &p, int splitk,
                                   cudaStream_t stream) {
  if (g_s8_splitk_override >= 0)
    splitk = g_s8_splitk_override;
  GemmS8LimbExactParams pl = p;
  const bool aperm_ok = (pl.a_perm != 0 && (Cfg::TB::kM % 16) == 0
                         && (pl.M % 16) == 0 && pl.Mhalf * 2 == pl.M);
  if (!aperm_ok) pl.a_perm = 0;
  if (splitk <= 0 && !aperm_ok) pl.ts1_decline();
  pl.ts1_confirm();
  if (splitk > 0)
    launch_s8limb_exact_splitk<Cfg>(pl, splitk, stream);
  else
    launch_s8limb_exact<Cfg>(pl, stream);
}

template <typename Cfg, int MM, int LV>
__global__ void __launch_bounds__(Cfg::kThreads)
gemm_s8limb_lstack_splitk_kernel(GemmS8LimbExactParams p,
                                 unsigned long long *Cacc, int splitk) {
  using Mma = typename Cfg::Mma;
  using TB = typename Cfg::TB;
  using WP = typename Cfg::WP;
  constexpr int NL = 8;

  extern __shared__ char smem_buf_base[];
  char* smem_buf = (char*)smem_buf_base;
  typename Mma::SharedStorage &shared_storage =
      *reinterpret_cast<typename Mma::SharedStorage *>(smem_buf);

  const int cta_n = blockIdx.x;
  const int slice = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp_id = tid / 32;
  const int lane = tid % 32;

  const int ktiles = (p.K + TB::kK - 1) / TB::kK;
  const int per = (ktiles + splitk - 1) / splitk;
  const int tile0 = slice * per;
  if (tile0 >= ktiles) return;
  const int tile1 = min(tile0 + per, ktiles);
  const int k0 = tile0 * TB::kK;
  const int k1 = min(tile1 * TB::kK, p.K);
  const int gemm_k_iterations = tile1 - tile0;
  const int Mstack = NL * MM;

  typename Mma::IteratorA::Params params_A(cutlass::layout::RowMajor(p.K));
  typename Mma::IteratorB::Params params_B(
      cutlass::layout::ColumnMajor(p.bkcat ? p.LVLS * p.K : p.K));

  cutlass::MatrixCoord tb_offset_A{0, k0};
  cutlass::MatrixCoord tb_offset_B{k0, cta_n * TB::kN};

  typename Mma::FragmentC accum[LV];

  CUTLASS_PRAGMA_UNROLL
  for (int j = 0; j < LV; ++j) {
    accum[j].clear();
    typename Mma::IteratorA iterator_A(
        params_A, const_cast<int8_t *>(p.A), {Mstack, k1}, tid, tb_offset_A);
    typename Mma::IteratorB iterator_B(
        params_B,
        const_cast<int8_t *>(p.B) + (p.bkcat ? (long long)(LV - 1 - j) * p.K
                                             : (long long)j * p.N * p.K),
        {k1, p.N}, tid, tb_offset_B);

    Mma mma(shared_storage, tid, warp_id, lane);
    mma(gemm_k_iterations, accum[j], iterator_A, iterator_B, accum[j]);

    cutlass::arch::cp_async_wait<0>();
    __syncthreads();
  }

  constexpr int IterM = WP::kM / 16;
  constexpr int IterN = WP::kN / 8;
  constexpr int RPT = MM / 8;
  const int col0 = cta_n * TB::kN + warp_id * WP::kN + (lane & 3) * 2;
  const int r0 = lane >> 2;

  CUTLASS_PRAGMA_UNROLL
  for (int ni = 0; ni < IterN; ++ni) {
    CUTLASS_PRAGMA_UNROLL
    for (int q = 0; q < 2; ++q) {
      const int n = col0 + ni * 8 + q;
      if (n >= p.N) continue;
      CUTLASS_PRAGMA_UNROLL
      for (int hm = 0; hm < RPT; ++hm) {
        const int row = r0 + 8 * hm;
        unsigned long long acc64 = 0ull;
        CUTLASS_PRAGMA_UNROLL
        for (int t = NL - 1; t >= 0; --t) {
          int s = 0;
          CUTLASS_PRAGMA_UNROLL
          for (int j = 0; j < LV; ++j) {
            const int i = t - j;
            if (i < 0) continue;
            const int g = i * MM + 8 * hm;
            const int mi = g >> 4;
            const int hh = (g >> 3) & 1;
            s += accum[j][(ni * IterM + mi) * 4 + 2 * hh + q];
          }
          acc64 = (acc64 << 8) + (unsigned long long)(long long)s;
        }
        atomicAdd(&Cacc[(long long)row * p.N + n], acc64);
      }
    }
  }
}

template <typename Cfg, int MM, int LV>
static void launch_s8limb_lstack(const GemmS8LimbExactParams &p, int splitk,
                                 cudaStream_t stream) {
  GemmS8LimbExactParams pp = p;
  pp.ts1_confirm();
  dim3 block(Cfg::kThreads, 1, 1);
  int smem = int(sizeof(typename Cfg::Mma::SharedStorage));
  const int gx = (pp.N + Cfg::TB::kN - 1) / Cfg::TB::kN;
  const size_t elems = (size_t)pp.M * pp.N;
  unsigned long long *Cacc = s8_splitk_scratch(elems, stream);
  if (smem >= 48 * 1024) {
    cudaFuncSetAttribute(gemm_s8limb_lstack_splitk_kernel<Cfg, MM, LV>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  }
  gemm_s8limb_lstack_splitk_kernel<Cfg, MM, LV>
      <<<dim3(gx, 1, splitk), block, smem, stream>>>(pp, Cacc, splitk);
  const int fthreads = 256;
  const size_t felems = (pp.ts1_pair && pp.log2_div)
                            ? (size_t)pp.Mhalf * pp.N : elems;
  const int fblocks = (int)((felems + fthreads - 1) / fthreads);
  s8_finalize_launch(pp, Cacc, fblocks, stream);
}

template <int MM, int LV>
static void dispatch_s8limb_lstack(const GemmS8LimbExactParams &p, cudaStream_t stream) {
  constexpr int SM = 8 * MM;
  using WideCfg = GemmS8LimbCfgT<SM, 128, 64, SM, 16, 3>;
  using NarrowCfg = GemmS8LimbCfgT<SM, 64, 128, SM, 16, 3>;
  if (p.N >= 4096) launch_s8limb_lstack<WideCfg, MM, LV>(p, p.N >= 8192 ? 2 : 4, stream);
  else             launch_s8limb_lstack<NarrowCfg, MM, LV>(p, p.N >= 2048 ? 4 : 16, stream);
}

template <class RNG>
__device__ __forceinline__ void gemv_ts_predraw(RegStream<3>* rs, const MaskBlock<RNG>& mblk,
                                                const GemmS8LimbExactParams& p, long long key) {
  mask_predraw<3, RNG>(rs, mblk, maskedml_ts1_seed(p), (unsigned long long)key, 0u);
}
template <class RNG, int PAIRS> struct gemv_ts1_inplace {
  static const bool value = (std::is_same<RNG, maskedml_philox::PhiloxStreamG<1, false>>::value && PAIRS <= 16) ||
                            (std::is_same<RNG, maskedml_chacha::ChaChaStream>::value && PAIRS < 16);
};
template <class RNG, int PAIRS> struct gemv_ts1_pool {
  static const int words = (PAIRS > 0 && s8_one_word_ts<RNG>::value && !mask_is_hwfifo<RNG>::value && !gemv_ts1_inplace<RNG, PAIRS>::value)
                               ? mask_fill_words<RNG, 1, PAIRS>::value : 0;
};
template <class RNG, int COLS, int H>
__device__ __forceinline__ void gemv_ts1_fill(unsigned int* s, const MaskBlock<RNG>& mblk, const GemmS8LimbExactParams& p) {
  if constexpr (gemv_ts1_pool<RNG, COLS * H>::words > 0) {
    const int left = p.N - (int)blockIdx.x * COLS;
    mask_cta_fill<RNG, 1, COLS * H>(s, mblk, maskedml_ts1_seed(p), (u64)blockIdx.y * gridDim.x + blockIdx.x,
                                    (left < COLS ? left : COLS) * H);
  }
}
template <class RNG, int PAIRS>
__device__ __forceinline__ unsigned int gemv_ts1_draw(const MaskBlock<RNG>& mblk, const GemmS8LimbExactParams& p, int e) {
  if constexpr (gemv_ts1_inplace<RNG, PAIRS>::value) {
    constexpr int W = mask_block_words<RNG>::value;
    RNG st;
    mask_init(&st, mblk, maskedml_ts1_seed(p),
              ((u64)blockIdx.y * gridDim.x + blockIdx.x) * mask_fill_words<RNG, 1, PAIRS>::blocks + (unsigned int)(e / W), 0);
    if constexpr (W == 16) {
      maskedml_chacha::chacha_stream_refill(&st);
      return st.zero ? 0u : maskedml_chacha::chacha_select(st.w, e % W);
    } else {
      return maskedml_philox::philox_select_n<W>(st.w, e % W);
    }
  }
  return 0u;
}
static void gemv_pair_or_decline(GemmS8LimbExactParams& p, int MM) {
  if (p.ts1_pair && (p.M != MM || p.Mhalf * 2 != p.M)) p.ts1_decline();
}
template <int MM, int PAIRS, class RNG>
__device__ __forceinline__ void gemv_ts_pair_epilogue(const GemmS8LimbExactParams& p, const MaskBlock<RNG>& mblk, bool one,
                                                       const unsigned int* s, int e0, unsigned int own,
                                                       RegStream<3>* rs, const long long (&rv)[MM],
                                                       int lane, int m, int n, int m0, int N) {
  constexpr int H = MM / 2;
  long long x0 = 0, x1 = 0;
  CUTLASS_PRAGMA_UNROLL
  for (int mm = 0; mm < H; ++mm) {
    const long long a = __shfl_sync(0xffffffffu, rv[mm], 0);
    const long long b = __shfl_sync(0xffffffffu, rv[mm + H], 0);
    if (m == mm) { x0 = a; x1 = b; }
  }
  if (m < 0 || m >= H || n < 0 || n >= N) return;
  const int gm0 = m0 + m, gm1 = m0 + m + H;
  if (gm1 >= p.M) return;
  u64 a0, a1;
  if (one) {
    unsigned int mw = own;
    if constexpr (gemv_ts1_pool<RNG, PAIRS>::words > 0) mw = s[e0 + m];
    s8_fin_ts1<RNG>(mblk, p, (long long)n * H + m, mw, (u64)x0, (u64)x1, &a0, &a1);
  } else {
    ts::ts_biased(rs, (u64)x0, (u64)x1, p.log2_div, &a0, &a1);
  }
  long long r0 = (long long)a0, r1 = (long long)a1;
  if (p.bias != nullptr && gm0 < p.Mhalf)
    r0 = (long long)((unsigned long long)r0 + (unsigned long long)__ldg(p.bias + n));
  if (p.bias != nullptr && gm1 < p.Mhalf)
    r1 = (long long)((unsigned long long)r1 + (unsigned long long)__ldg(p.bias + n));
  if (p.res != nullptr) {
    r0 = (long long)((unsigned long long)r0 + (unsigned long long)__ldg(p.res + (long long)gm0 * N + n));
    r1 = (long long)((unsigned long long)r1 + (unsigned long long)__ldg(p.res + (long long)gm1 * N + n));
  }
  p.C[(long long)gm0 * N + n] = r0;
  p.C[(long long)gm1 * N + n] = r1;
}

template <int MM, int LV, int TN, int TK, class RNG>
__global__ void __launch_bounds__(TN * 32)
gemm_s8limb_gemv_kernel(GemmS8LimbExactParams p) {
  MaskBlock<RNG> mblk;
  constexpr int NL = 8;
  constexpr int TK4 = TK / 4;          // int32 (char4) groups per K-tile
  constexpr int ROWS = NL * MM;        // A rows resident in smem
  extern __shared__ int32_t As_base[];
  constexpr int H = MM / 2;
  unsigned int* s_mw = (unsigned int*)((char*)As_base + gemm_mask_bytes<RNG>());   // the truncation words of the block
  int32_t* As = (int32_t*)(s_mw + gemv_ts1_pool<RNG, TN * H>::words);  // [ROWS][TK4] char4-packed A tile

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int col = blockIdx.x * TN + warp;   // output column this warp owns
  const int m0 = blockIdx.y * MM;           // first A/C row this block owns
  const int K = p.K, N = p.N;
  const int K4 = K >> 2;                     // full char4 groups (K % 4 == 0)
  const long long NK = (long long)N * K;     // B per-level byte stride
  const bool ts_pair = MM >= 2 && p.ts1_pair && p.log2_div;
  const bool one = ts_pair && s8_ts1_ok<RNG>(p.log2_div);
  if (one) gemv_ts1_fill<RNG, TN, H>(s_mw, mblk, p);
  unsigned int own = 0u;
  if (one && col < N && lane < H) own = gemv_ts1_draw<RNG, TN * H>(mblk, p, warp * H + lane);
  RegStream<3> tsw;
  if (ts_pair && !one && col < N && lane < MM / 2)
    gemv_ts_predraw<RNG>(&tsw, mblk, p, (long long)col * (MM / 2) + lane);

  const int32_t *Bcol[LV];
  if (col < N) {
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < LV; ++j)
      Bcol[j] = reinterpret_cast<const int32_t *>(
          p.bkcat ? p.B + (long long)col * LV * K + (long long)(LV - 1 - j) * K
                  : p.B + (long long)j * NK + (long long)col * K);
  }

  int acc[NL][MM];
  CUTLASS_PRAGMA_UNROLL
  for (int t = 0; t < NL; ++t)
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < MM; ++m) acc[t][m] = 0;

  for (int g0 = 0; g0 < K4; g0 += TK4) {
    const int tk4 = min(TK4, K4 - g0);
    // All warps load the tile of A together.
    for (int idx = tid; idx < ROWS * tk4; idx += TN * 32) {
      const int r = idx / tk4;
      const int kk = idx - r * tk4;
      const int i = r / MM;
      const int m = m0 + (r - i * MM);
      As[r * TK4 + kk] = m < p.M
          ? __ldg(reinterpret_cast<const int32_t *>(
                p.A + ((long long)i * p.M + m) * K) + g0 + kk)
          : 0;
    }
    __syncthreads();
    if (col < N) {
      for (int gg = lane; gg < tk4; gg += 32) {
        int32_t b4[LV];
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < LV; ++j) b4[j] = __ldg(Bcol[j] + g0 + gg);
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < NL; ++i)
          CUTLASS_PRAGMA_UNROLL
          for (int m = 0; m < MM; ++m) {
            const int a4 = As[(i * MM + m) * TK4 + gg];
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < LV; ++j)
              if (i + j < NL) acc[i + j][m] = __dp4a(a4, b4[j], acc[i + j][m]);
          }
      }
    }
    __syncthreads();
  }

  // Sum over the warp; each product of limbs fits 32 bits
  CUTLASS_PRAGMA_UNROLL
  for (int t = 0; t < NL; ++t)
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < MM; ++m) {
      int v = acc[t][m];
      CUTLASS_PRAGMA_UNROLL
      for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
      acc[t][m] = v;
    }

  long long rv[MM];
  CUTLASS_PRAGMA_UNROLL
  for (int m = 0; m < MM; ++m) rv[m] = 0;
  if (lane == 0 && col < N) {
    const int n = col;
    const unsigned long long cc = (unsigned long long)__ldg(p.cconst + n);
    const unsigned long long sc =
        p.sint ? (unsigned long long)__ldg(p.sint + n) : 1ull;
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < MM; ++m) {
      const int gm = m0 + m;
      if (gm >= p.M) break;
      unsigned long long acc64 = 0ull;
      CUTLASS_PRAGMA_UNROLL
      for (int t = NL - 1; t >= 0; --t)
        acc64 = (acc64 << 8) + (unsigned long long)(long long)acc[t][m];
      long long r = (long long)((acc64 + cc) * sc);
      if (p.pre_add != nullptr)
        r = (long long)((unsigned long long)r +
                        (unsigned long long)__ldg(p.pre_add + (long long)gm * N + n));
      rv[m] = r;
    }
  }

  if (ts_pair) {
    gemv_ts_pair_epilogue<MM, TN * H, RNG>(p, mblk, one, s_mw, warp * H, own, &tsw, rv, lane, lane < MM / 2 ? lane : -1, col, m0, N);
  } else if (lane == 0 && col < N) {
    const int n = col;
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < MM; ++m) {
      const int gm = m0 + m;
      if (gm >= p.M) break;
      long long r = rv[m];
      if (p.bias != nullptr && gm < p.Mhalf)
        r = (long long)((unsigned long long)r +
                        (unsigned long long)__ldg(p.bias + n));
      if (p.res != nullptr)
        r = (long long)((unsigned long long)r +
                        (unsigned long long)__ldg(p.res + (long long)gm * N + n));
      p.C[(long long)gm * N + n] = r;
    }
  }
}

template <int MM, int LV, int TN, int TK, class RNG>
static void launch_s8limb_gemv(const GemmS8LimbExactParams &p,
                               cudaStream_t stream) {
  const int smem = 8 * MM * TK + gemm_mask_bytes<RNG>()  // ROWS * TK4 * sizeof(int32)
                 + 4 * gemv_ts1_pool<RNG, TN * (MM / 2)>::words;
  dim3 grid((p.N + TN - 1) / TN, (p.M + MM - 1) / MM, 1);
  dim3 block(TN * 32, 1, 1);
  if (smem >= 48 * 1024)
    cudaFuncSetAttribute(gemm_s8limb_gemv_kernel<MM, LV, TN, TK, RNG>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  GemmS8LimbExactParams pl = p;
  gemv_pair_or_decline(pl, MM);
  pl.ts1_confirm();
  gemm_s8limb_gemv_kernel<MM, LV, TN, TK, RNG><<<grid, block, smem, stream>>>(pl);
}

template <int MM, int LV, int TN, int TK>
__global__ void __launch_bounds__(TN * 32)
gemm_s8limb_gemv_splitk_kernel(GemmS8LimbExactParams p,
                               unsigned long long *Cacc, int splitk) {
  constexpr int NL = 8;
  constexpr int TK4 = TK / 4;
  constexpr int ROWS = NL * MM;
  extern __shared__ int32_t As_base[];
  int32_t* As = (int32_t*)As_base;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int col = blockIdx.x * TN + warp;
  const int m0 = blockIdx.y * MM;
  const int K = p.K, N = p.N;
  const int K4 = K >> 2;
  const long long NK = (long long)N * K;

  const int ntiles = (K4 + TK4 - 1) / TK4;
  const int per = (ntiles + splitk - 1) / splitk;
  const int t0 = blockIdx.z * per;
  if (t0 >= ntiles) return;
  const int t1 = min(t0 + per, ntiles);

  const int32_t *Bcol[LV];
  if (col < N) {
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < LV; ++j)
      Bcol[j] = reinterpret_cast<const int32_t *>(
          p.bkcat ? p.B + (long long)col * LV * K + (long long)(LV - 1 - j) * K
                  : p.B + (long long)j * NK + (long long)col * K);
  }

  int acc[NL][MM];
  CUTLASS_PRAGMA_UNROLL
  for (int t = 0; t < NL; ++t)
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < MM; ++m) acc[t][m] = 0;

  for (int g0 = t0 * TK4; g0 < t1 * TK4; g0 += TK4) {
    const int tk4 = min(TK4, K4 - g0);
    for (int idx = tid; idx < ROWS * tk4; idx += TN * 32) {
      const int r = idx / tk4;
      const int kk = idx - r * tk4;
      const int i = r / MM;
      const int m = m0 + (r - i * MM);
      As[r * TK4 + kk] = m < p.M
          ? __ldg(reinterpret_cast<const int32_t *>(
                p.A + ((long long)i * p.M + m) * K) + g0 + kk)
          : 0;
    }
    __syncthreads();
    if (col < N) {
      for (int gg = lane; gg < tk4; gg += 32) {
        int32_t b4[LV];
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < LV; ++j) b4[j] = __ldg(Bcol[j] + g0 + gg);
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < NL; ++i)
          CUTLASS_PRAGMA_UNROLL
          for (int m = 0; m < MM; ++m) {
            const int a4 = As[(i * MM + m) * TK4 + gg];
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < LV; ++j)
              if (i + j < NL) acc[i + j][m] = __dp4a(a4, b4[j], acc[i + j][m]);
          }
      }
    }
    __syncthreads();
  }

  CUTLASS_PRAGMA_UNROLL
  for (int t = 0; t < NL; ++t)
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < MM; ++m) {
      int v = acc[t][m];
      CUTLASS_PRAGMA_UNROLL
      for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
      acc[t][m] = v;
    }

  if (lane == 0 && col < N) {
    const int n = col;
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < MM; ++m) {
      const int gm = m0 + m;
      if (gm >= p.M) break;
      unsigned long long acc64 = 0ull;
      CUTLASS_PRAGMA_UNROLL
      for (int t = NL - 1; t >= 0; --t)
        acc64 = (acc64 << 8) + (unsigned long long)(long long)acc[t][m];
      atomicAdd(&Cacc[(long long)gm * N + n], acc64);
    }
  }
}

template <int MM, int LV, int TN, int TK>
static void launch_s8limb_gemv_splitk(const GemmS8LimbExactParams &p, int splitk,
                                      cudaStream_t stream) {
  const int smem = 8 * MM * TK;
  const long long elems = (long long)p.M * p.N;
  unsigned long long *Cacc = s8_splitk_scratch(elems, stream);
  dim3 grid((p.N + TN - 1) / TN, (p.M + MM - 1) / MM, (unsigned)splitk);
  dim3 block(TN * 32, 1, 1);
  if (smem >= 48 * 1024)
    cudaFuncSetAttribute(gemm_s8limb_gemv_splitk_kernel<MM, LV, TN, TK>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  GemmS8LimbExactParams pl = p;
  pl.ts1_confirm();
  gemm_s8limb_gemv_splitk_kernel<MM, LV, TN, TK>
      <<<grid, block, smem, stream>>>(pl, Cacc, splitk);
  const int fthreads = 256;
  const size_t felems = (p.ts1_pair && p.log2_div)
                            ? (size_t)p.Mhalf * p.N : elems;
  const int fblocks = (int)((felems + fthreads - 1) / fthreads);
  s8_finalize_launch(p, Cacc, fblocks, stream);
}

static constexpr int gemv_log2(int v) {
  return v <= 1 ? 0 : 1 + gemv_log2(v / 2);
}

template <int MM, int TN, int Q>
static __device__ __forceinline__ void gemv_vec_stage(
    const GemmS8LimbExactParams &p, int4 *As4, int m0, int g04, int tq,
    int tid) {
  constexpr int NL = 8;
  constexpr int ROWS = NL * MM;
  constexpr int LOG2Q = gemv_log2(Q);
  static_assert((Q & (Q - 1)) == 0, "Q must be a power of two");
  for (int idx = tid; idx < ROWS * Q; idx += TN * 32) {
    const int r = idx >> LOG2Q;
    const int kq = idx & (Q - 1);
    if (kq >= tq) continue;
    const int i = r / MM;
    const int m = m0 + (r - i * MM);
    As4[r * Q + kq] = m < p.M
        ? __ldg(reinterpret_cast<const int4 *>(
              p.A + ((long long)i * p.M + m) * p.K) + g04 + kq)
        : make_int4(0, 0, 0, 0);
  }
}

template <int MM, int LV, int UF, int Q>
static __device__ __forceinline__ void gemv_vec_body(
    const int4 *As4, const int4 *const Bv[LV], int q0, int tq, int lane,
    int acc[8][MM]) {
  constexpr int NL = 8;
  int q = lane;
  for (; q + 32 * (UF - 1) < tq; q += 32 * UF) {
    int4 b[UF][LV];
    CUTLASS_PRAGMA_UNROLL
    for (int u = 0; u < UF; ++u)
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < LV; ++j) b[u][j] = __ldg(Bv[j] + q0 + q + 32 * u);
    CUTLASS_PRAGMA_UNROLL
    for (int u = 0; u < UF; ++u)
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < NL; ++i)
        CUTLASS_PRAGMA_UNROLL
        for (int m = 0; m < MM; ++m) {
          const int4 a4 = As4[(i * MM + m) * Q + q + 32 * u];
          CUTLASS_PRAGMA_UNROLL
          for (int j = 0; j < LV; ++j)
            if (i + j < NL) {
              acc[i + j][m] = __dp4a(a4.x, b[u][j].x, acc[i + j][m]);
              acc[i + j][m] = __dp4a(a4.y, b[u][j].y, acc[i + j][m]);
              acc[i + j][m] = __dp4a(a4.z, b[u][j].z, acc[i + j][m]);
              acc[i + j][m] = __dp4a(a4.w, b[u][j].w, acc[i + j][m]);
            }
        }
  }
  for (; q < tq; q += 32) {
    int4 b[LV];
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < LV; ++j) b[j] = __ldg(Bv[j] + q0 + q);
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < NL; ++i)
      CUTLASS_PRAGMA_UNROLL
      for (int m = 0; m < MM; ++m) {
        const int4 a4 = As4[(i * MM + m) * Q + q];
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < LV; ++j)
          if (i + j < NL) {
            acc[i + j][m] = __dp4a(a4.x, b[j].x, acc[i + j][m]);
            acc[i + j][m] = __dp4a(a4.y, b[j].y, acc[i + j][m]);
            acc[i + j][m] = __dp4a(a4.z, b[j].z, acc[i + j][m]);
            acc[i + j][m] = __dp4a(a4.w, b[j].w, acc[i + j][m]);
          }
      }
  }
}

template <int MM, int LV, int TN, int TK, int UF, int MB, class RNG>
__global__ void __launch_bounds__(TN * 32, MB ? MB : 1)
gemm_s8limb_gemv_vec_kernel(GemmS8LimbExactParams p) {
  MaskBlock<RNG> mblk;
  constexpr int NL = 8;
  constexpr int TK4 = TK / 4;
  constexpr int Q = TK4 / 4;
  static_assert((TK4 & (TK4 - 1)) == 0, "TK4 must be a power of two");
  extern __shared__ int4 As4v_base[];
  constexpr int H = MM / 2;
  unsigned int* s_mw = (unsigned int*)((char*)As4v_base + gemm_mask_bytes<RNG>());   // the truncation words of the block
  int4* As4v = (int4*)(s_mw + gemv_ts1_pool<RNG, TN * H>::words);   // [NL*MM][Q] int4-packed A tile

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int col = blockIdx.x * TN + warp;
  const int m0 = blockIdx.y * MM;
  const int K = p.K, N = p.N;
  const int K4 = K >> 2;
  const long long NK = (long long)N * K;
  const bool ts_pair = MM >= 2 && p.ts1_pair && p.log2_div;
  const bool one = ts_pair && s8_ts1_ok<RNG>(p.log2_div);
  if (one) gemv_ts1_fill<RNG, TN, H>(s_mw, mblk, p);
  unsigned int own = 0u;
  if (one && col < N && lane < H) own = gemv_ts1_draw<RNG, TN * H>(mblk, p, warp * H + lane);
  RegStream<3> tsw;
  if (ts_pair && !one && col < N && lane < MM / 2)
    gemv_ts_predraw<RNG>(&tsw, mblk, p, (long long)col * (MM / 2) + lane);

  const int4 *Bv[LV];
  if (col < N) {
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < LV; ++j)
      Bv[j] = reinterpret_cast<const int4 *>(
          p.bkcat ? p.B + (long long)col * LV * K + (long long)(LV - 1 - j) * K
                  : p.B + (long long)j * NK + (long long)col * K);
  }

  int acc[NL][MM];
  CUTLASS_PRAGMA_UNROLL
  for (int t = 0; t < NL; ++t)
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < MM; ++m) acc[t][m] = 0;

  for (int g0 = 0; g0 < K4; g0 += TK4) {
    const int tk4 = min(TK4, K4 - g0);
    const int tq = tk4 >> 2;   // whole quads: the K % 16 dispatch guard
    gemv_vec_stage<MM, TN, Q>(p, As4v, m0, g0 >> 2, tq, tid);
    __syncthreads();
    if (col < N) gemv_vec_body<MM, LV, UF, Q>(As4v, Bv, g0 >> 2, tq, lane, acc);
    __syncthreads();
  }

  CUTLASS_PRAGMA_UNROLL
  for (int t = 0; t < NL; ++t)
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < MM; ++m) {
      int v = acc[t][m];
      CUTLASS_PRAGMA_UNROLL
      for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
      acc[t][m] = v;
    }

  long long rv[MM];
  CUTLASS_PRAGMA_UNROLL
  for (int m = 0; m < MM; ++m) rv[m] = 0;
  if (lane == 0 && col < N) {
    const int n = col;
    const unsigned long long cc = (unsigned long long)__ldg(p.cconst + n);
    const unsigned long long sc =
        p.sint ? (unsigned long long)__ldg(p.sint + n) : 1ull;
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < MM; ++m) {
      const int gm = m0 + m;
      if (gm >= p.M) break;
      unsigned long long acc64 = 0ull;
      CUTLASS_PRAGMA_UNROLL
      for (int t = NL - 1; t >= 0; --t)
        acc64 = (acc64 << 8) + (unsigned long long)(long long)acc[t][m];
      long long r = (long long)((acc64 + cc) * sc);
      if (p.pre_add != nullptr)
        r = (long long)((unsigned long long)r +
                        (unsigned long long)__ldg(p.pre_add + (long long)gm * N + n));
      rv[m] = r;
    }
  }

  if (ts_pair) {
    gemv_ts_pair_epilogue<MM, TN * H, RNG>(p, mblk, one, s_mw, warp * H, own, &tsw, rv, lane, lane < MM / 2 ? lane : -1, col, m0, N);
  } else if (lane == 0 && col < N) {
    const int n = col;
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < MM; ++m) {
      const int gm = m0 + m;
      if (gm >= p.M) break;
      long long r = rv[m];
      if (p.bias != nullptr && gm < p.Mhalf)
        r = (long long)((unsigned long long)r +
                        (unsigned long long)__ldg(p.bias + n));
      if (p.res != nullptr)
        r = (long long)((unsigned long long)r +
                        (unsigned long long)__ldg(p.res + (long long)gm * N + n));
      p.C[(long long)gm * N + n] = r;
    }
  }
}

template <int MM, int LV, int TN, int TK, int UF, class RNG>
static void launch_s8limb_gemv_vec(const GemmS8LimbExactParams &p,
                                   cudaStream_t stream) {
  const int smem = 8 * MM * TK + gemm_mask_bytes<RNG>()
                 + 4 * gemv_ts1_pool<RNG, TN * (MM / 2)>::words;
  dim3 grid((p.N + TN - 1) / TN, (p.M + MM - 1) / MM, 1);
  dim3 block(TN * 32, 1, 1);
  if (smem >= 48 * 1024)
    cudaFuncSetAttribute(gemm_s8limb_gemv_vec_kernel<MM, LV, TN, TK, UF, 0, RNG>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  GemmS8LimbExactParams pl = p;
  gemv_pair_or_decline(pl, MM);
  pl.ts1_confirm();
  gemm_s8limb_gemv_vec_kernel<MM, LV, TN, TK, UF, 0, RNG>
      <<<grid, block, smem, stream>>>(pl);
}

// The same with K divided among several thread blocks
template <int MM, int LV, int TN, int TK, int UF, int MB = 0>
__global__ void __launch_bounds__(TN * 32, MB ? MB : 1)
gemm_s8limb_gemv_vec_splitk_kernel(GemmS8LimbExactParams p,
                                   unsigned long long *Cacc, int splitk) {
  constexpr int NL = 8;
  constexpr int TK4 = TK / 4;
  constexpr int Q = TK4 / 4;
  static_assert((TK4 & (TK4 - 1)) == 0, "TK4 must be a power of two");
  extern __shared__ int4 As4v_base[];
  int4* As4v = (int4*)As4v_base;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int col = blockIdx.x * TN + warp;
  const int m0 = blockIdx.y * MM;
  const int K = p.K, N = p.N;
  const int K4 = K >> 2;
  const long long NK = (long long)N * K;

  const int ntiles = (K4 + TK4 - 1) / TK4;
  const int per = (ntiles + splitk - 1) / splitk;
  const int t0 = blockIdx.z * per;
  if (t0 >= ntiles) return;   // precedes every __syncthreads()
  const int t1 = min(t0 + per, ntiles);

  const int4 *Bv[LV];
  if (col < N) {
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < LV; ++j)
      Bv[j] = reinterpret_cast<const int4 *>(
          p.bkcat ? p.B + (long long)col * LV * K + (long long)(LV - 1 - j) * K
                  : p.B + (long long)j * NK + (long long)col * K);
  }

  int acc[NL][MM];
  CUTLASS_PRAGMA_UNROLL
  for (int t = 0; t < NL; ++t)
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < MM; ++m) acc[t][m] = 0;

  for (int g0 = t0 * TK4; g0 < t1 * TK4; g0 += TK4) {
    const int tk4 = min(TK4, K4 - g0);
    const int tq = tk4 >> 2;
    gemv_vec_stage<MM, TN, Q>(p, As4v, m0, g0 >> 2, tq, tid);
    __syncthreads();
    if (col < N) gemv_vec_body<MM, LV, UF, Q>(As4v, Bv, g0 >> 2, tq, lane, acc);
    __syncthreads();
  }

  CUTLASS_PRAGMA_UNROLL
  for (int t = 0; t < NL; ++t)
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < MM; ++m) {
      int v = acc[t][m];
      CUTLASS_PRAGMA_UNROLL
      for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
      acc[t][m] = v;
    }

  if (lane == 0 && col < N) {
    const int n = col;
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < MM; ++m) {
      const int gm = m0 + m;
      if (gm >= p.M) break;
      unsigned long long acc64 = 0ull;
      CUTLASS_PRAGMA_UNROLL
      for (int t = NL - 1; t >= 0; --t)
        acc64 = (acc64 << 8) + (unsigned long long)(long long)acc[t][m];
      atomicAdd(&Cacc[(long long)gm * N + n], acc64);
    }
  }
}

template <int MM, int LV, int TN, int TK, int UF>
static void launch_s8limb_gemv_vec_splitk(const GemmS8LimbExactParams &p,
                                          int splitk, cudaStream_t stream) {
  const int smem = 8 * MM * TK;
  const long long elems = (long long)p.M * p.N;
  unsigned long long *Cacc = s8_splitk_scratch(elems, stream);
  dim3 grid((p.N + TN - 1) / TN, (p.M + MM - 1) / MM, (unsigned)splitk);
  dim3 block(TN * 32, 1, 1);
  if (smem >= 48 * 1024)
    cudaFuncSetAttribute(gemm_s8limb_gemv_vec_splitk_kernel<MM, LV, TN, TK, UF>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  GemmS8LimbExactParams pl = p;
  pl.ts1_confirm();
  gemm_s8limb_gemv_vec_splitk_kernel<MM, LV, TN, TK, UF>
      <<<grid, block, smem, stream>>>(pl, Cacc, splitk);
  const int fthreads = 256;
  const size_t felems = (p.ts1_pair && p.log2_div)
                            ? (size_t)p.Mhalf * p.N : elems;
  const int fblocks = (int)((felems + fthreads - 1) / fthreads);
  s8_finalize_launch(p, Cacc, fblocks, stream);
}

template <int MM, int LV, int UF, int Q, int CN>
static __device__ __forceinline__ void gemv_vecc_body(
    const int4 *As4, const int4 *const Bv[CN][LV], int q0, int tq, int lane,
    int acc[8][MM][CN]) {
  constexpr int NL = 8;
  int q = lane;
  for (; q + 32 * (UF - 1) < tq; q += 32 * UF) {
    int4 b[UF][CN][LV];
    CUTLASS_PRAGMA_UNROLL
    for (int u = 0; u < UF; ++u)
      CUTLASS_PRAGMA_UNROLL
      for (int c = 0; c < CN; ++c)
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < LV; ++j)
          b[u][c][j] = __ldg(Bv[c][j] + q0 + q + 32 * u);
    CUTLASS_PRAGMA_UNROLL
    for (int u = 0; u < UF; ++u)
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < NL; ++i)
        CUTLASS_PRAGMA_UNROLL
        for (int m = 0; m < MM; ++m) {
          const int4 a4 = As4[(i * MM + m) * Q + q + 32 * u];
          CUTLASS_PRAGMA_UNROLL
          for (int c = 0; c < CN; ++c)
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < LV; ++j)
              if (i + j < NL) {
                acc[i + j][m][c] = __dp4a(a4.x, b[u][c][j].x, acc[i + j][m][c]);
                acc[i + j][m][c] = __dp4a(a4.y, b[u][c][j].y, acc[i + j][m][c]);
                acc[i + j][m][c] = __dp4a(a4.z, b[u][c][j].z, acc[i + j][m][c]);
                acc[i + j][m][c] = __dp4a(a4.w, b[u][c][j].w, acc[i + j][m][c]);
              }
        }
  }
  for (; q < tq; q += 32) {
    int4 b[CN][LV];
    CUTLASS_PRAGMA_UNROLL
    for (int c = 0; c < CN; ++c)
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < LV; ++j) b[c][j] = __ldg(Bv[c][j] + q0 + q);
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < NL; ++i)
      CUTLASS_PRAGMA_UNROLL
      for (int m = 0; m < MM; ++m) {
        const int4 a4 = As4[(i * MM + m) * Q + q];
        CUTLASS_PRAGMA_UNROLL
        for (int c = 0; c < CN; ++c)
          CUTLASS_PRAGMA_UNROLL
          for (int j = 0; j < LV; ++j)
            if (i + j < NL) {
              acc[i + j][m][c] = __dp4a(a4.x, b[c][j].x, acc[i + j][m][c]);
              acc[i + j][m][c] = __dp4a(a4.y, b[c][j].y, acc[i + j][m][c]);
              acc[i + j][m][c] = __dp4a(a4.z, b[c][j].z, acc[i + j][m][c]);
              acc[i + j][m][c] = __dp4a(a4.w, b[c][j].w, acc[i + j][m][c]);
            }
      }
  }
}

template <int MM, int LV, int TN, int TK, int UF, int CN, int MB, class RNG>
__global__ void __launch_bounds__(TN * 32, MB ? MB : 1)
gemm_s8limb_gemv_vecc_kernel(GemmS8LimbExactParams p) {
  MaskBlock<RNG> mblk;
  constexpr int NL = 8;
  constexpr int TK4 = TK / 4;
  constexpr int Q = TK4 / 4;
  static_assert((TK4 & (TK4 - 1)) == 0, "TK4 must be a power of two");
  extern __shared__ int4 As4v_base[];
  constexpr int H = MM / 2;
  unsigned int* s_mw = (unsigned int*)((char*)As4v_base + gemm_mask_bytes<RNG>());   // the truncation words of the block
  int4* As4v = (int4*)(s_mw + gemv_ts1_pool<RNG, TN * CN * H>::words);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int col0 = (blockIdx.x * TN + warp) * CN;
  const int m0 = blockIdx.y * MM;
  const int K = p.K, N = p.N;
  const int K4 = K >> 2;
  const long long NK = (long long)N * K;
  static_assert(CN * (MM / 2) <= 32, "one lane per (column, row pair)");
  const bool ts_pair = MM >= 2 && p.ts1_pair && p.log2_div;
  const bool one = ts_pair && s8_ts1_ok<RNG>(p.log2_div);
  if (one) gemv_ts1_fill<RNG, TN * CN, H>(s_mw, mblk, p);
  unsigned int own = 0u;
  if (one && lane < CN * H && col0 + lane / (MM / 2) < N) own = gemv_ts1_draw<RNG, TN * CN * H>(mblk, p, warp * CN * H + lane);
  RegStream<3> tsw;
  if (ts_pair && !one && lane < CN * (MM / 2) && col0 + lane / (MM / 2) < N)
    gemv_ts_predraw<RNG>(&tsw, mblk, p,
                         (long long)(col0 + lane / (MM / 2)) * (MM / 2) + lane % (MM / 2));

  const int4 *Bv[CN][LV];
  if (col0 < N) {
    CUTLASS_PRAGMA_UNROLL
    for (int c = 0; c < CN; ++c) {
      const long long cc = min(col0 + c, N - 1);
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < LV; ++j)
        Bv[c][j] = reinterpret_cast<const int4 *>(
            p.bkcat ? p.B + cc * LV * K + (long long)(LV - 1 - j) * K
                    : p.B + (long long)j * NK + cc * K);
    }
  }

  int acc[NL][MM][CN];
  CUTLASS_PRAGMA_UNROLL
  for (int t = 0; t < NL; ++t)
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < MM; ++m)
      CUTLASS_PRAGMA_UNROLL
      for (int c = 0; c < CN; ++c) acc[t][m][c] = 0;

  for (int g0 = 0; g0 < K4; g0 += TK4) {
    const int tk4 = min(TK4, K4 - g0);
    const int tq = tk4 >> 2;
    gemv_vec_stage<MM, TN, Q>(p, As4v, m0, g0 >> 2, tq, tid);
    __syncthreads();
    if (col0 < N)
      gemv_vecc_body<MM, LV, UF, Q, CN>(As4v, Bv, g0 >> 2, tq, lane, acc);
    __syncthreads();
  }

  CUTLASS_PRAGMA_UNROLL
  for (int t = 0; t < NL; ++t)
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < MM; ++m)
      CUTLASS_PRAGMA_UNROLL
      for (int c = 0; c < CN; ++c) {
        int v = acc[t][m][c];
        CUTLASS_PRAGMA_UNROLL
        for (int off = 16; off > 0; off >>= 1)
          v += __shfl_down_sync(0xffffffffu, v, off);
        acc[t][m][c] = v;
      }

  CUTLASS_PRAGMA_UNROLL
  for (int c = 0; c < CN; ++c) {
    const int n = col0 + c;
    long long rv[MM];
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < MM; ++m) rv[m] = 0;
    if (lane == 0 && n < N) {
      const unsigned long long cc = (unsigned long long)__ldg(p.cconst + n);
      const unsigned long long sc =
          p.sint ? (unsigned long long)__ldg(p.sint + n) : 1ull;
      CUTLASS_PRAGMA_UNROLL
      for (int m = 0; m < MM; ++m) {
        const int gm = m0 + m;
        if (gm >= p.M) break;
        unsigned long long acc64 = 0ull;
        CUTLASS_PRAGMA_UNROLL
        for (int t = NL - 1; t >= 0; --t)
          acc64 = (acc64 << 8) + (unsigned long long)(long long)acc[t][m][c];
        long long r = (long long)((acc64 + cc) * sc);
        if (p.pre_add != nullptr)
          r = (long long)((unsigned long long)r +
                          (unsigned long long)__ldg(p.pre_add + (long long)gm * N + n));
        rv[m] = r;
      }
    }

    if (ts_pair) {
      const int m = (lane >= c * H && lane < (c + 1) * H) ? lane - c * H : -1;
      gemv_ts_pair_epilogue<MM, TN * CN * H, RNG>(p, mblk, one, s_mw, (warp * CN + c) * H, own, &tsw, rv, lane, m, n, m0, N);
    } else if (lane == 0 && n < N) {
      CUTLASS_PRAGMA_UNROLL
      for (int m = 0; m < MM; ++m) {
        const int gm = m0 + m;
        if (gm >= p.M) break;
        long long r = rv[m];
        if (p.bias != nullptr && gm < p.Mhalf)
          r = (long long)((unsigned long long)r +
                          (unsigned long long)__ldg(p.bias + n));
        if (p.res != nullptr)
          r = (long long)((unsigned long long)r +
                          (unsigned long long)__ldg(p.res + (long long)gm * N + n));
        p.C[(long long)gm * N + n] = r;
      }
    }
  }
}

template <int MM, int LV, int TN, int TK, int UF, int CN, class RNG>
static void launch_s8limb_gemv_vecc(const GemmS8LimbExactParams &p,
                                    cudaStream_t stream) {
  const int smem = 8 * MM * TK + gemm_mask_bytes<RNG>()
                 + 4 * gemv_ts1_pool<RNG, TN * CN * (MM / 2)>::words;
  dim3 grid((p.N + TN * CN - 1) / (TN * CN), (p.M + MM - 1) / MM, 1);
  dim3 block(TN * 32, 1, 1);
  if (smem >= 48 * 1024)
    cudaFuncSetAttribute(gemm_s8limb_gemv_vecc_kernel<MM, LV, TN, TK, UF, CN, 0, RNG>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  GemmS8LimbExactParams pl = p;
  gemv_pair_or_decline(pl, MM);
  pl.ts1_confirm();
  gemm_s8limb_gemv_vecc_kernel<MM, LV, TN, TK, UF, CN, 0, RNG>
      <<<grid, block, smem, stream>>>(pl);
}

// The same with K divided among several thread blocks
template <int MM, int LV, int TN, int TK, int UF, int CN, int MB = 0>
__global__ void __launch_bounds__(TN * 32, MB ? MB : 1)
gemm_s8limb_gemv_vecc_splitk_kernel(GemmS8LimbExactParams p,
                                    unsigned long long *Cacc, int splitk) {
  constexpr int NL = 8;
  constexpr int TK4 = TK / 4;
  constexpr int Q = TK4 / 4;
  static_assert((TK4 & (TK4 - 1)) == 0, "TK4 must be a power of two");
  extern __shared__ int4 As4v_base[];
  int4* As4v = (int4*)As4v_base;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int col0 = (blockIdx.x * TN + warp) * CN;
  const int m0 = blockIdx.y * MM;
  const int K = p.K, N = p.N;
  const int K4 = K >> 2;
  const long long NK = (long long)N * K;

  const int ntiles = (K4 + TK4 - 1) / TK4;
  const int per = (ntiles + splitk - 1) / splitk;
  const int t0 = blockIdx.z * per;
  if (t0 >= ntiles) return;   // precedes every __syncthreads()
  const int t1 = min(t0 + per, ntiles);

  const int4 *Bv[CN][LV];
  if (col0 < N) {
    CUTLASS_PRAGMA_UNROLL
    for (int c = 0; c < CN; ++c) {
      const long long cc = min(col0 + c, N - 1);
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < LV; ++j)
        Bv[c][j] = reinterpret_cast<const int4 *>(
            p.bkcat ? p.B + cc * LV * K + (long long)(LV - 1 - j) * K
                    : p.B + (long long)j * NK + cc * K);
    }
  }

  int acc[NL][MM][CN];
  CUTLASS_PRAGMA_UNROLL
  for (int t = 0; t < NL; ++t)
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < MM; ++m)
      CUTLASS_PRAGMA_UNROLL
      for (int c = 0; c < CN; ++c) acc[t][m][c] = 0;

  for (int g0 = t0 * TK4; g0 < t1 * TK4; g0 += TK4) {
    const int tk4 = min(TK4, K4 - g0);
    const int tq = tk4 >> 2;
    gemv_vec_stage<MM, TN, Q>(p, As4v, m0, g0 >> 2, tq, tid);
    __syncthreads();
    if (col0 < N)
      gemv_vecc_body<MM, LV, UF, Q, CN>(As4v, Bv, g0 >> 2, tq, lane, acc);
    __syncthreads();
  }

  CUTLASS_PRAGMA_UNROLL
  for (int t = 0; t < NL; ++t)
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < MM; ++m)
      CUTLASS_PRAGMA_UNROLL
      for (int c = 0; c < CN; ++c) {
        int v = acc[t][m][c];
        CUTLASS_PRAGMA_UNROLL
        for (int off = 16; off > 0; off >>= 1)
          v += __shfl_down_sync(0xffffffffu, v, off);
        acc[t][m][c] = v;
      }

  if (lane == 0 && col0 < N) {
    CUTLASS_PRAGMA_UNROLL
    for (int c = 0; c < CN; ++c) {
      const int n = col0 + c;
      if (n >= N) break;
      CUTLASS_PRAGMA_UNROLL
      for (int m = 0; m < MM; ++m) {
        const int gm = m0 + m;
        if (gm >= p.M) break;
        unsigned long long acc64 = 0ull;
        CUTLASS_PRAGMA_UNROLL
        for (int t = NL - 1; t >= 0; --t)
          acc64 = (acc64 << 8) + (unsigned long long)(long long)acc[t][m][c];
        atomicAdd(&Cacc[(long long)gm * N + n], acc64);
      }
    }
  }
}

template <int MM, int LV, int TN, int TK, int UF, int CN>
static void launch_s8limb_gemv_vecc_splitk(const GemmS8LimbExactParams &p,
                                           int splitk, cudaStream_t stream) {
  const int smem = 8 * MM * TK;
  const long long elems = (long long)p.M * p.N;
  unsigned long long *Cacc = s8_splitk_scratch(elems, stream);
  dim3 grid((p.N + TN * CN - 1) / (TN * CN), (p.M + MM - 1) / MM,
            (unsigned)splitk);
  dim3 block(TN * 32, 1, 1);
  if (smem >= 48 * 1024)
    cudaFuncSetAttribute(
        gemm_s8limb_gemv_vecc_splitk_kernel<MM, LV, TN, TK, UF, CN>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  GemmS8LimbExactParams pl = p;
  pl.ts1_confirm();
  gemm_s8limb_gemv_vecc_splitk_kernel<MM, LV, TN, TK, UF, CN>
      <<<grid, block, smem, stream>>>(pl, Cacc, splitk);
  const int fthreads = 256;
  const size_t felems = (p.ts1_pair && p.log2_div)
                            ? (size_t)p.Mhalf * p.N : elems;
  const int fblocks = (int)((felems + fthreads - 1) / fthreads);
  s8_finalize_launch(p, Cacc, fblocks, stream);
}

static inline int gemv_splitk_for(const GemmS8LimbExactParams &p) {
  if (p.N < 256) return 0;
  if (p.N <= 1024) return p.K >= 4096 ? 8 : 4;
  if (p.N <= 4096 || p.K >= 8192) return p.K >= 8192 ? 8 : 4;
  return 0;
}

template <int MM, int TN, int TK>
static inline void gemv_lv(const GemmS8LimbExactParams &p, cudaStream_t stream) {
  const int sk = gemv_splitk_for(p);
  if (sk > 1 && (p.K >> 2) > (TK / 4)) {
    if (p.LVLS == 2) launch_s8limb_gemv_splitk<MM, 2, TN, TK>(p, sk, stream);
    else             launch_s8limb_gemv_splitk<MM, 3, TN, TK>(p, sk, stream);
    return;
  }
  if (p.LVLS == 2)
    MASKEDML_MASK_DISPATCH((launch_s8limb_gemv<MM, 2, TN, TK, RNGSEL>(p, stream)));
  else
    MASKEDML_MASK_DISPATCH((launch_s8limb_gemv<MM, 3, TN, TK, RNGSEL>(p, stream)));
}

static inline bool gemv_vec_legal(const GemmS8LimbExactParams &p) {
  return (p.K & 15) == 0 &&
         ((uintptr_t)p.A & 15) == 0 && ((uintptr_t)p.B & 15) == 0;
}

static constexpr int GEMV_VEC_TK = 4096;

static inline bool gemv_vec_keeps_split(const GemmS8LimbExactParams &p) {
  if (p.K == 2560 || p.K == 4096) return true;
  const int sk = gemv_splitk_for(p);
  return !(sk > 1 && (p.K >> 2) <= (GEMV_VEC_TK / 4));
}

static inline bool gemv_vec_shape(const GemmS8LimbExactParams &p) {
  return p.K >= 2560 && p.N >= 1024 && gemv_vec_keeps_split(p);
}

template <int MM, int LV, int TN, int TK, int UF>
static inline void gemv_vec_go(const GemmS8LimbExactParams &p, cudaStream_t stream) {
  const int sk = gemv_splitk_for(p);
  if (sk > 1 && (p.K >> 2) > (TK / 4))
    launch_s8limb_gemv_vec_splitk<MM, LV, TN, TK, UF>(p, sk, stream);
  else
    MASKEDML_MASK_DISPATCH((launch_s8limb_gemv_vec<MM, LV, TN, TK, UF, RNGSEL>(p, stream)));
}

template <int MM, int LV, int TN, int TK, int UF, int CN>
static inline void gemv_vecc_go(const GemmS8LimbExactParams &p, cudaStream_t stream) {
  const int sk = gemv_splitk_for(p);
  if (sk > 1 && (p.K >> 2) > (TK / 4))
    launch_s8limb_gemv_vecc_splitk<MM, LV, TN, TK, UF, CN>(p, sk, stream);
  else
    MASKEDML_MASK_DISPATCH((launch_s8limb_gemv_vecc<MM, LV, TN, TK, UF, CN, RNGSEL>(p, stream)));
}

static inline bool gemv_vecc_shape(const GemmS8LimbExactParams &p) {
  if (p.K == 14336 || p.K == 17408) return true;
  return (p.K == 4096 || p.K == 5120) && p.N >= 14336;
}

template <int MM, int TK>
static void dispatch_s8limb_gemv(const GemmS8LimbExactParams &p, cudaStream_t stream) {
  if (gemv_vec_legal(p) && gemv_vec_shape(p)) {
    if (gemv_vecc_shape(p)) {
      if (p.LVLS == 2) gemv_vecc_go<MM, 2, 16, TK, 2, 2>(p, stream);
      else             gemv_vecc_go<MM, 3, 16, TK, 1, 2>(p, stream);
    } else {
      if (p.LVLS == 2) gemv_vec_go<MM, 2, 16, TK, 2>(p, stream);
      else             gemv_vec_go<MM, 3, 16, TK, 2>(p, stream);
    }
  } else if (p.N <= 1024) {
    gemv_lv<MM, 8, 1024>(p, stream);
  } else {
    gemv_lv<MM, 16, 1024>(p, stream);
  }
}

void cutlass_gemm_s8limb_exact(const int8_t *A, const int8_t *B,
                               const int64_t *cconst, int64_t *C,
                               int M, int K, int N, int NL, int LVLS,
                               int log2_div, const int64_t *bias, int Mhalf,
                               const int64_t *res, int akcat, int bkcat,
                               unsigned long long ts1_seed, int *fused_out,
                               int a_perm, const long long *ts1_seed_dev,
                               long long ts1_seed_off) {
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  GemmS8LimbExactParams p{A, B, cconst, C, M, K, N, NL, LVLS, log2_div,
                          bias, Mhalf, res, nullptr, nullptr, 0, 0, akcat, bkcat};
  p.ts1_seed_dev = ts1_seed_dev;
  p.ts1_seed_off = ts1_seed_off;
  const bool ts1_mode = (fused_out != nullptr);
  if (fused_out) *fused_out = 0;
  p.a_perm = a_perm;
  if (ts1_mode) {
    p.ts1_fused_out = fused_out;
    if (log2_div > 0 && Mhalf > 0 && Mhalf * 2 == M) {
      p.ts1_seed = ts1_seed;
      p.ts1_pair = 1;
    } else {
      p.ts1_decline();
    }
  }
  if (a_perm && !s8_ts1_ok<GemmMaskRng>(log2_div))
    throw std::runtime_error("exact int8-limb GEMM: the fused rescale takes shifts of 1 to 29 bits");
  do {
    if (!a_perm && !akcat && NL == 8 && (LVLS == 2 || LVLS == 3) &&
        (M == 8 || M == 16) && N >= 256) {
      if (M == 16) {
        if (LVLS == 2) dispatch_s8limb_lstack<16, 2>(p, stream);
        else           dispatch_s8limb_lstack<16, 3>(p, stream);
      } else {
        if (LVLS == 2) dispatch_s8limb_lstack<8, 2>(p, stream);
        else           dispatch_s8limb_lstack<8, 3>(p, stream);
      }
      break;
    }
    if (!a_perm && !akcat && NL == 8 && (LVLS == 2 || LVLS == 3) &&
        (K % 4 == 0) && (M == 2 || M == 4)) {
      if (M == 2) dispatch_s8limb_gemv<2, 4096>(p, stream);
      else        dispatch_s8limb_gemv<4, 2048>(p, stream);
      break;
    }
    if (K >= 2048) {
      if (M <= 16) {
        const int sk = (N <= 64 && M > 4) ? 32 : 0;
        s8_exact_launch<GemmS8LimbCfgT<16, 64, 128, 16, 32, 3>>(p, sk, stream);
      } else if (M <= 256) {
        if (N <= 64)
          s8_exact_launch<GemmS8LimbCfgT<16, 64, 128, 16, 32, 3>>(p, 0, stream);
        else if (N >= 2048) {
          const int sk = (K >= 4096 && N <= 2560) ? 2 : 0;
          s8_exact_launch<GemmS8LimbCfgT<64, 128, 64, 32, 32, 4>>(p, sk, stream);
        } else {
          const int sk = ((K == 2560 && N == 1024) ? 4
                          : (K == 3072 && N == 768 && LVLS >= 2) ? 4 : 0);
          s8_exact_launch<GemmS8LimbCfgT<64, 64, 128, 32, 32, 3>>(p, sk, stream);
        }
      } else if (N <= 64) {
        const long long mt = (M + 63) / 64, kt = (K + 127) / 128;
        long long want = (256 + mt - 1) / mt, kcap = (kt + 7) / 8;
        if (kcap > want) want = kcap;
        long long sk = 2;
        while (sk < want) sk <<= 1;
        if (sk > kt) sk = kt;
        if (sk < 2) sk = 2;
        if (mt >= 128) sk = 0;
        s8_exact_launch<GemmS8LimbCfgT<64, 32, 128, 32, 32, 3>>(
            p, (int)sk, stream);
      } else {
        const long long big_ctas =
            ((M + 127) / 128LL) * ((N + 127) / 128LL);
        if (LVLS >= 2 && N >= 1024 && big_ctas >= 64
            && s8_cfg_fits<GemmS8LimbCfgT<128, 128, 128, 64, 32, 3>>()) {
          if (K >= 8192 &&
              s8_cfg_fits<GemmS8LimbCfgT<128, 192, 128, 64, 48, 3>>()) {
            s8_exact_launch<GemmS8LimbCfgT<128, 192, 128, 64, 48, 3>>(
                p, 0, stream);
            break;
          }
          using BigCfg = GemmS8LimbCfgT<128, 128, 128, 64, 32, 3>;
          const int sk = big_ctas >= 128 ? 0 : 2;
          if (sk == 0 && s8_exact_streamk_try<BigCfg>(p, stream)) break;
          s8_exact_launch<BigCfg>(p, sk, stream);
          break;
        }
        const int sk = ((K == 3072 && N == 768 && M == 2048 && LVLS >= 2)
                        ? 4
                        : (K == 2560 && N == 1024 && M == 512 && LVLS >= 2)
                        ? 2 : 0);
        s8_exact_launch<GemmS8LimbCfgT<64, 128, 64, 32, 32, 4>>(p, sk, stream);
      }
    } else if (N >= 2048) {
      s8_exact_launch<GemmS8LimbCfgT<128, 64, 64, 32, 32, 4>>(p, 0, stream);
    } else if (M >= 4096) {
      const int sk = (K == 768 && N <= 64) ? (M <= 4096 ? 4 : 2) : 0;
      s8_exact_launch<GemmS8LimbCfgT<128, 64, 64, 32, 32, 4>>(p, sk, stream);
    } else {
      const int sk = ((K == 768 && N <= 64 && M > 256)
                      ? (M <= 1024 ? 8 : 4) : 0);
      s8_exact_launch<GemmS8LimbFusedCfg>(p, sk, stream);
    }
  } while (0);
  cudaError_t result = cudaGetLastError();
  if (result != cudaSuccess) {
    throw std::runtime_error(
        std::string("exact int8-limb GEMM kernel failed: ")
        + cudaGetErrorString(result)
        + " [M=" + std::to_string(p.M) + " K=" + std::to_string(p.K)
        + " N=" + std::to_string(p.N) + " NL=" + std::to_string(p.NL)
        + " LVLS=" + std::to_string(p.LVLS)
        + " smem_optin=" + std::to_string(s8_smem_optin()) + "]");
  }
}

bool cutlass_gemm_s8limb_exact_scatter(const int8_t *A, const int8_t *B,
                                       const int64_t *cconst, int64_t *C,
                                       int M, int K, int N, int NL, int LVLS,
                                       int log2_div, const int64_t *bias,
                                       int Mhalf, const int64_t *res,
                                       const int64_t *cmap, int n_valid,
                                       long long ldc, int akcat, int bkcat,
                                       unsigned long long ts1_seed,
                                       const long long *ts1_seed_dev,
                                       long long ts1_seed_off) {
  if (NL != 8 || (LVLS != 2 && LVLS != 3) || N > 64) return false;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  GemmS8LimbExactParams p{A, B, cconst, C, M, K, N, NL, LVLS, log2_div,
                          bias, Mhalf, res, nullptr, nullptr, 0, 0,
                          akcat, bkcat};
  p.ts1_seed = ts1_seed;
  p.ts1_seed_dev = ts1_seed_dev;
  p.ts1_seed_off = ts1_seed_off;
  p.ts1_pair = ((ts1_seed || ts1_seed_dev) && Mhalf * 2 == M) ? 1 : 0;
  if (p.ts1_pair == 0 && p.log2_div != 0) {
    p.bias = nullptr;
    p.res = nullptr;
  }
  if (M > 256) {
    if (K < 2048 && K == 768) return false;
    const long long mt = (M + 63) / 64, kt = (K + 127) / 128;
    long long want = (256 + mt - 1) / mt, kcap = (kt + 7) / 8;
    if (kcap > want) want = kcap;
    long long sk = 2;
    while (sk < want) sk <<= 1;
    if (sk > kt) sk = kt;
    if (sk < 2) sk = 2;
    const int fk = (int)sk;
    if (fk <= 0) return false;
    launch_s8limb_exact_scatter<GemmS8LimbCfgT<64, 32, 128, 32, 32, 3>>(
        p, fk, cmap, n_valid, ldc, stream);
    return true;
  }
  return false;
}

#endif

}
