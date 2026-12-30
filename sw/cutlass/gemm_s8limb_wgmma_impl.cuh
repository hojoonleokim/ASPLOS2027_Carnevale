// 64-bit GEMM from products of 8-bit limbs with wgmma instructions (H100)
#pragma once

#include "aes_root.cuh"
#include "mask_stream.cuh"
#include "gemm_s8limb_wgmma_ts1.cuh"
#include "trunc_ts.cuh"
#include <cstdint>
#include <cstdio>
#include <type_traits>

#include <cuda_runtime.h>

#include <cute/tensor.hpp>
#include <cute/atom/mma_atom.hpp>

#include "wgmma_limb_common.cuh"
#include "maskedml_knobs.h"

using namespace cute;

static constexpr int WGL_NT = 128;      // columns per thread block
static constexpr int WGL_BLK_K = 128;
static constexpr int WGL_NL = 8;        // limbs of the activation

template <int THREADS, bool CG>
static CUTE_HOST_DEVICE constexpr auto lin_cpy_zfill() {
  using ZAtom =
      typename std::conditional<CG, SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<uint128_t>,
                                SM80_CP_ASYNC_CACHEALWAYS_ZFILL<uint128_t>>::type;
  return make_tiled_copy(
      Copy_Atom<ZAtom, int8_t>{},
      Layout<Shape<Int<THREADS / 8>, _8>, Stride<_8, _1>>{},
      Layout<Shape<_1, _16>>{});
}

template <int LVLS>
static CUTE_DEVICE void lin_cursor_advance(int& pt, int& pp, int& pk, int g) {
  if (++pk == g) {
    pk = 0;
    const int np = (pt + 1 < LVLS) ? (pt + 1) : LVLS;
    if (++pp == np) {
      pp = 0;
      --pt;
    }
  }
  if (pt < 0) {
    pt = 0;
    pp = 0;
    pk = 0;
  }
}

template <int ROWS, int BLK_K, class Cpy, class ThrC, class SmemT, class PredT>
static CUTE_DEVICE void lin_stage_copy_pred(Cpy const& cpy, ThrC const& tc,
                                            const int8_t* base, int ld,
                                            int ktile, SmemT const& sD, int w,
                                            PredT const& pr) {
  Tensor mg = make_tensor(make_gmem_ptr(base + (long long)ktile * BLK_K),
                          Shape<Int<ROWS>, Int<BLK_K>>{},
                          make_stride(ld, Int<1>{}));
  copy_if(cpy, pr, tc.partition_S(mg), sD(_, _, _, w));
}

template <class RNG, int LVLS, int STAGES, int WGS, int KP, bool CG,
          bool PADD = false, bool TS3 = false>
__global__ void __launch_bounds__(128 * WGS)
    gemm_s8limb_wgmma_kernel(const int8_t *A, const int8_t *B,
                             const int64_t *cconst, int64_t *C,
                             const int64_t *bias, const int64_t *res, int M,
                             int K, int N, int log2_div, int Mhalf, int ntm,
                             int ntn, int gsw, const int64_t *pre_add = nullptr,
                             int a_perm = 0, unsigned long long ts1_seed = 0,
                             const long long *ts1_seed_dev = nullptr,
                             long long ts1_seed_off = 0) {
  using Tile = wgl::WgTile<64 * WGS, WGL_NT, WGL_BLK_K, STAGES, WGS, CG>;
  constexpr int TM = 64 * WGS;
  constexpr int PRE = wgl::wg_pre<STAGES, WGS, KP>();
  constexpr bool WAR2 = (WGS == 2 && KP == 0);
  static_assert(wgl::wg_ring_ok<STAGES, WGS, KP>(), "illegal ring geometry");

  MaskBlock<RNG> mblk;
  extern __shared__ __align__(1024) int8_t storage[];
  int8_t *smem = storage + mask_smem<RNG>::words * sizeof(unsigned int);
  const int tid = threadIdx.x;

  int cta_m, cta_n;
  {
    const int tile = (int)blockIdx.x;
    if (gsw > 1) {
      const int per = gsw * ntm;
      const int band = tile / per;
      const int rem = tile - band * per;
      const int n_lo = band * gsw;
      const int gw = (ntn - n_lo < gsw) ? (ntn - n_lo) : gsw;
      cta_m = rem / gw;
      cta_n = n_lo + (rem - cta_m * gw);
    } else {
      cta_m = tile / ntn;
      cta_n = tile - cta_m * ntn;
    }
  }

  const int g = K / WGL_BLK_K;
  const int m0 = cta_m * TM;
  const int n0 = cta_n * WGL_NT;

  Tensor sA = make_tensor(make_smem_ptr(smem), Tile::sA_layout());
  Tensor sB = make_tensor(make_smem_ptr(smem + Tile::kSmemA), Tile::sB_layout());

  auto mma = Tile::mma();
  ThrMMA thr = mma.get_slice(tid);
  Tensor tCrA = thr.make_fragment_A(thr.partition_A(sA));
  Tensor tCrB = thr.make_fragment_B(thr.partition_B(sB));
  Tensor acc = partition_fragment_C(mma, Shape<Int<TM>, Int<WGL_NT>>{});
  constexpr int kAcc = decltype(size(acc))::value;
  Tensor cD = make_identity_tensor(Shape<Int<TM>, Int<WGL_NT>>{});
  Tensor tCcD = thr.partition_C(cD);

  auto cpy = Tile::cpy();
  auto cpz = lin_cpy_zfill<Tile::THREADS, CG>();
  ThrCopy tca = cpy.get_slice(tid);
  ThrCopy tcz = cpz.get_slice(tid);
  Tensor tAsA = tcz.partition_D(as_position_independent_swizzle_tensor(sA));
  Tensor tBsB = tca.partition_D(as_position_independent_swizzle_tensor(sB));

  Tensor cA = make_identity_tensor(Shape<Int<TM>, Int<WGL_BLK_K>>{});
  Tensor tAcA = tcz.partition_S(cA);
  Tensor tApA = make_tensor<bool>(
      make_shape(Int<1>{}, size<1>(tAsA), size<2>(tAsA)));
  CUTE_UNROLL
  for (int i = 0; i < size<1>(tAsA); ++i) {
    CUTE_UNROLL
    for (int j = 0; j < size<2>(tAsA); ++j)
      tApA(0, i, j) = (m0 + get<0>(tAcA(0, i, j))) < M;
  }

  auto layA3 = tCrA(_, _, _, 0).layout();
  auto layB3 = tCrB(_, _, _, 0).layout();
  auto itA_base = tCrA(_, _, _, 0).data();
  auto itB_base = tCrB(_, _, _, 0).data();
  constexpr uint32_t stepA = (uint32_t)TM * WGL_BLK_K / 16;
  constexpr uint32_t stepB = (uint32_t)WGL_NT * WGL_BLK_K / 16;
  auto itA = itA_base;
  auto itB = itB_base;

  const int8_t* Abase = A + (long long)m0 * K;
  const int8_t* Bbase = B + (long long)n0 * K;
  const int Mg = M * g;
  const int Ng = N * g;

  int pt = WGL_NL - 1, pp = 0, pk = 0, w = 0, r = 0;
  CUTE_UNROLL
  for (int s = 0; s < PRE; ++s) {
    lin_stage_copy_pred<TM, WGL_BLK_K>(cpz, tcz, Abase, K,
                                       (pt - pp) * Mg + pk, tAsA, w, tApA);
    wgl::wg_stage_copy<WGL_NT, WGL_BLK_K>(cpy, tca, Bbase, K, pp * Ng + pk,
                                          tBsB, w);
    cp_async_fence();
    lin_cursor_advance<LVLS>(pt, pp, pk, g);
    w = (w + 1 == STAGES) ? 0 : w + 1;
  }

  unsigned long long acc64[kAcc];
  CUTE_UNROLL
  for (int e = 0; e < kAcc; ++e) acc64[e] = 0ull;

  for (int t = WGL_NL - 1; t >= 0; --t) {
    const int np = (t + 1 < LVLS) ? (t + 1) : LVLS;
    const int ntiles = np * g;
    clear(acc);

    for (int kt = 0; kt < ntiles; ++kt) {
      if constexpr (WAR2) __syncthreads();
      lin_stage_copy_pred<TM, WGL_BLK_K>(cpz, tcz, Abase, K,
                                         (pt - pp) * Mg + pk, tAsA, w, tApA);
      wgl::wg_stage_copy<WGL_NT, WGL_BLK_K>(cpy, tca, Bbase, K, pp * Ng + pk,
                                            tBsB, w);
      cp_async_fence();
      lin_cursor_advance<LVLS>(pt, pp, pk, g);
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
      acc64[e] = (acc64[e] << 8) + (unsigned long long)(long long)(int)acc(e);
  }
  cp_async_wait<0>();

  if constexpr (!mask_is_nodraw<RNG>::value) {
    if (a_perm) {
      const unsigned long long seed =
          ts1_seed_dev ? (unsigned long long)ts1_seed_dev[ts1_seed_off]
                       : ts1_seed;
      if constexpr (wgl_one_word_ts<RNG>::value) {
        wgl_ts1_tile<kAcc, 16>(mblk, seed, acc64, tCcD, m0, n0, M, N, Mhalf, cconst, bias, res, C, log2_div);
        return;
      }
      CUTE_UNROLL
      for (int e = 0; e < kAcc; ++e) {
        const int row = m0 + get<0>(tCcD(e));
        if ((row & 8) != 0)
          continue;
        const int ep = e + 2;
        if (row + 8 >= M)
          continue;
        const int n = n0 + get<1>(tCcD(e));
        const long long g0 = (long long)(row >> 4) * 8 + (long long)(row & 7);
        const long long i0 = g0 * (long long)N + n;
        const unsigned long long cc = (unsigned long long)__ldg(cconst + n);
        long long q0, q1;
        ts::ts_biased_pair<RNG>(mblk, seed, (unsigned long long)i0,
                                acc64[e] + cc, acc64[ep] + cc, log2_div, &q0,
                                &q1);
        if (bias != nullptr)
          q0 = (long long)((unsigned long long)q0 +
                           (unsigned long long)__ldg(bias + n));
        if (res != nullptr) {
          q0 = (long long)((unsigned long long)q0 +
                           (unsigned long long)__ldg(res + i0));
          q1 = (long long)((unsigned long long)q1 +
                           (unsigned long long)__ldg(res + i0 +
                                                     (long long)Mhalf * N));
        }
        C[i0] = q0;
        C[i0 + (long long)Mhalf * N] = q1;
      }
      return;
    }
  }
  CUTE_UNROLL
  for (int e = 0; e < kAcc; ++e) {
    const int row = m0 + get<0>(tCcD(e));
    const int n = n0 + get<1>(tCcD(e));
    if (row >= M) continue;
    const long long idx = (long long)row * N + n;
    long long v = (long long)(acc64[e] + (unsigned long long)__ldg(cconst + n));
    if (bias != nullptr && row < Mhalf)
      v = (long long)((unsigned long long)v +
                      (unsigned long long)__ldg(bias + n));
    if (res != nullptr)
      v = (long long)((unsigned long long)v +
                      (unsigned long long)__ldg(res + idx));
    C[idx] = v;
  }
}

bool gemm_s8limb_wgmma_tma_try(
    const int8_t *A, const int8_t *B, const int64_t *cconst, int64_t *C,
    const int64_t *bias, const int64_t *res, int M, int K, int N,
    int lvls, int log2_div, int Mhalf, unsigned long long ts1_seed,
    const long long *ts1_seed_dev, long long ts1_seed_off,
    int kp, cudaStream_t stream);

struct WgLinArgs {
  const int8_t* A;
  const int8_t* B;
  const int64_t* cconst;
  int64_t* C;
  const int64_t* bias;
  const int64_t* res;
  int M, K, N, log2_div, Mhalf;
  unsigned long long ts1_seed = 0;
  const long long *ts1_seed_dev =
      nullptr;
  long long ts1_seed_off = 0;
};

template <class RNG, int LVLS, int KP>
static bool wgl_launch(const WgLinArgs &a, cudaStream_t stream) {
  constexpr bool CG = true;
  constexpr int WGS = 2;
  constexpr int STAGES = 5;
  using Tile = wgl::WgTile<64 * WGS, WGL_NT, WGL_BLK_K, STAGES, WGS, CG>;
  constexpr int smem_sz =
      Tile::smem_bytes() + mask_smem<RNG>::words * sizeof(unsigned int);
  static_assert((smem_sz + 1024) <= 232448,
                "2-WG stage budget: STAGES exceeds the per-SM smem");
  static const bool smem_ok = wgl::wg_set_smem(
      gemm_s8limb_wgmma_kernel<RNG, LVLS, STAGES, WGS, KP, CG, false, false>, smem_sz);
  if (!smem_ok) return false;
  const int ntm = (a.M + (64 * WGS) - 1) / (64 * WGS);
  const int ntn = a.N / WGL_NT;
  gemm_s8limb_wgmma_kernel<RNG, LVLS, STAGES, WGS, KP, CG, false, false>
      <<<dim3((unsigned)(ntm * ntn)), 128 * WGS, smem_sz, stream>>>(
          a.A, a.B, a.cconst, a.C, a.bias, a.res, a.M, a.K, a.N, a.log2_div,
          a.Mhalf, ntm, ntn, 11, nullptr, 1, a.ts1_seed,
          a.ts1_seed_dev, a.ts1_seed_off);
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) {
    fprintf(stderr,
            "wgmma linear GEMM launch failed (%s)\n",
            cudaGetErrorString(e));
    return false;
  }
  return true;
}

template <class RNG, int LVLS>
static bool wgl_dispatch_stage(const WgLinArgs &a, int kp, cudaStream_t stream) {
  if (kp == 0) return wgl_launch<RNG, LVLS, 0>(a, stream);
  if (kp == 1) return wgl_launch<RNG, LVLS, 1>(a, stream);
  return wgl_launch<RNG, LVLS, 2>(a, stream);
}

template <class RNG>
bool gemm_s8limb_wgmma_exec_rng(const WgLinArgs &a, int lvls, int kp, cudaStream_t stream) {
  return (lvls == 2) ? wgl_dispatch_stage<RNG, 2>(a, kp, stream)
                     : wgl_dispatch_stage<RNG, 3>(a, kp, stream);
}
