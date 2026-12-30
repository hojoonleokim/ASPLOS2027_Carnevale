// wgmma GEMM that loads the weights with the Tensor Memory Accelerator (H100)
#include "aes_root.cuh"
#include "mask_stream.cuh"
#include "gemm_s8limb_wgmma_ts1.cuh"
#include "trunc_ts.cuh"
#include <array>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <optional>

#include <cuda_runtime.h>

#include <cute/tensor.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>

#include "wgmma_limb_common.cuh"

using namespace cute;

static constexpr int WGL_NT = 128;
static constexpr int WGL_BLK_K = 128;
static constexpr int WGL_NL = 8;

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

template <class RNG, int LVLS, int STAGES, int KP, class TmaA, class TmaB,
          bool PADD = false>
__global__ void __launch_bounds__(256, 1) gemm_s8limb_wgmma_tma_kernel(
    CUTE_GRID_CONSTANT TmaA const tmaA, CUTE_GRID_CONSTANT TmaB const tmaB,
    const int64_t *cconst, int64_t *C, const int64_t *bias, const int64_t *res,
    int M, int K, int N, int log2_div, int Mhalf, int ntm, int ntn, int gsw,
    const int64_t *pre_add = nullptr, int a_perm = 0,
    unsigned long long ts1_seed = 0, const long long *ts1_seed_dev = nullptr,
    long long ts1_seed_off = 0, int swz_m = 0) {
  constexpr int WGS = 2;
  constexpr int TM = 64 * WGS;
  using Tile = wgl::WgTile<TM, WGL_NT, WGL_BLK_K, STAGES, WGS, true>;
  constexpr int PRE = wgl::wg_pre_tma<STAGES, KP>();
  static_assert(PRE >= 1 && STAGES >= 2 + KP, "tma ring needs STAGES >= 2+KP");

  MaskBlock<RNG> mblk;
  extern __shared__ __align__(1024) int8_t storage[];
  int8_t *smem = storage + mask_smem<RNG>::words * sizeof(unsigned int);
  int8_t* sm = wgl::wg_smem_align128(smem);
  uint64_t* full =
      reinterpret_cast<uint64_t*>(sm + Tile::kSmemA + Tile::kSmemB);
  uint64_t* empty = full + STAGES;
  const int tid = threadIdx.x;

  const int g = K / WGL_BLK_K;

  if (tid < 2 * STAGES) {
    if (tid < STAGES)
      wgl::wg_mbar_init(&full[tid], 1);
    else
      wgl::wg_mbar_init(&empty[tid - STAGES], 256);
  }
  wgl::wg_mbar_fence_init();
  __syncthreads();

  Tensor sA = make_tensor(make_smem_ptr(sm), Tile::sA_layout());
  Tensor sB = make_tensor(make_smem_ptr(sm + Tile::kSmemA), Tile::sB_layout());

  auto mma = Tile::mma();
  ThrMMA thr = mma.get_slice(tid);
  Tensor tCrA = thr.make_fragment_A(thr.partition_A(sA));
  Tensor tCrB = thr.make_fragment_B(thr.partition_B(sB));
  Tensor acc = partition_fragment_C(mma, Shape<Int<TM>, Int<WGL_NT>>{});
  constexpr int kAcc = decltype(size(acc))::value;
  Tensor cD = make_identity_tensor(Shape<Int<TM>, Int<WGL_NT>>{});
  Tensor tCcD = thr.partition_C(cD);

  auto layA3 = tCrA(_, _, _, 0).layout();
  auto layB3 = tCrB(_, _, _, 0).layout();
  auto itA_base = tCrA(_, _, _, 0).data();
  auto itB_base = tCrB(_, _, _, 0).data();
  constexpr uint32_t stepA = (uint32_t)TM * WGL_BLK_K / 16;
  constexpr uint32_t stepB = (uint32_t)WGL_NT * WGL_BLK_K / 16;
  auto itA = itA_base;
  auto itB = itB_base;

  auto mA = tmaA.get_tma_tensor(make_shape(M, K, (int)WGL_NL));
  auto mB = tmaB.get_tma_tensor(make_shape(N, K, (int)LVLS));
  auto thrA = tmaA.get_slice(0);
  auto thrB = tmaB.get_slice(0);
  auto sA1 = tile_to_shape(typename Tile::AtomK{},
                           Shape<Int<TM>, Int<WGL_BLK_K>, _1>{});
  auto sB1 = tile_to_shape(typename Tile::AtomK{},
                           Shape<Int<WGL_NT>, Int<WGL_BLK_K>, _1>{});

  constexpr int PAIRS = WGL_NL * LVLS - (LVLS * (LVLS - 1)) / 2;
  const int total = PAIRS * g;
  constexpr uint32_t TXB = (uint32_t)((TM + WGL_NT) * WGL_BLK_K);

  if (wgl::wg_tma_elect()) {
    cute::prefetch_tma_descriptor(tmaA.get_tma_descriptor());
    cute::prefetch_tma_descriptor(tmaB.get_tma_descriptor());
  }

  int w = 0, r = 0, rel_s = 0;
  uint32_t e_phase = 1;
  uint32_t f_phase = 0;
  int j_tot = 0, c_tot = 0, R_tot = 0;

  const int total_tiles = ntm * ntn;
  const int tile_step = (int)gridDim.x;
#pragma unroll 1
  for (int tile = (int)blockIdx.x; tile < total_tiles; tile += tile_step) {
    int cta_m, cta_n;
    if (swz_m > 1) {
      const int stripe_size = swz_m * ntn;
      const int stripe_id = tile / stripe_size;
      const int rem = tile - stripe_id * stripe_size;
      const int m_base = stripe_id * swz_m;
      const int m_in_stripe =
          (ntm - m_base < swz_m) ? (ntm - m_base) : swz_m;
      cta_n = rem / m_in_stripe;
      cta_m = m_base + (rem - cta_n * m_in_stripe);
    } else if (gsw > 1) {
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

    const int m0 = cta_m * TM;
    const int n0 = cta_n * WGL_NT;

    int pt = WGL_NL - 1, pp = 0, pk = 0;
    int j_tile = 0;
    if (wgl::wg_tma_elect()) {
      CUTE_UNROLL
      for (int s = 0; s < PRE; ++s) {
        if (j_tile < total) {
          if (j_tot >= STAGES) wgl::wg_mbar_wait(&empty[w], e_phase);
          wgl::wg_mbar_expect_tx(&full[w], TXB);
          Tensor gAt = local_tile(mA, Shape<Int<TM>, Int<WGL_BLK_K>, _1>{},
                                  make_coord(cta_m, pk, pt - pp));
          Tensor gBt = local_tile(mB, Shape<Int<WGL_NT>, Int<WGL_BLK_K>, _1>{},
                                  make_coord(cta_n, pk, pp));
          Tensor sAw = make_tensor(
              make_smem_ptr(sm + w * (TM * WGL_BLK_K)), sA1);
          Tensor sBw = make_tensor(
              make_smem_ptr(sm + Tile::kSmemA + w * (WGL_NT * WGL_BLK_K)), sB1);
          copy(tmaA.with(full[w]), thrA.partition_S(gAt), thrA.partition_D(sAw));
          copy(tmaB.with(full[w]), thrB.partition_S(gBt), thrB.partition_D(sBw));
          lin_cursor_advance<LVLS>(pt, pp, pk, g);
          ++j_tile;
          ++j_tot;
          if (++w == STAGES) { w = 0; e_phase ^= 1; }
        }
      }
    }

    unsigned long long acc64[kAcc];
    CUTE_UNROLL
    for (int e = 0; e < kAcc; ++e) acc64[e] = 0ull;

#pragma unroll 1
    for (int t = WGL_NL - 1; t >= 0; --t) {
      const int np = (t + 1 < LVLS) ? (t + 1) : LVLS;
      const int ntiles = np * g;
      clear(acc);

#pragma unroll 1
      for (int kt = 0; kt < ntiles; ++kt) {
        if (wgl::wg_tma_elect()) {
          if (j_tile < total) {
            if (j_tot >= STAGES) wgl::wg_mbar_wait(&empty[w], e_phase);
            wgl::wg_mbar_expect_tx(&full[w], TXB);
            Tensor gAt = local_tile(mA, Shape<Int<TM>, Int<WGL_BLK_K>, _1>{},
                                    make_coord(cta_m, pk, pt - pp));
            Tensor gBt = local_tile(mB, Shape<Int<WGL_NT>, Int<WGL_BLK_K>, _1>{},
                                    make_coord(cta_n, pk, pp));
            Tensor sAw = make_tensor(
                make_smem_ptr(sm + w * (TM * WGL_BLK_K)), sA1);
            Tensor sBw = make_tensor(
                make_smem_ptr(sm + Tile::kSmemA + w * (WGL_NT * WGL_BLK_K)),
                sB1);
            copy(tmaA.with(full[w]), thrA.partition_S(gAt),
                 thrA.partition_D(sAw));
            copy(tmaB.with(full[w]), thrB.partition_S(gBt),
                 thrB.partition_D(sBw));
            lin_cursor_advance<LVLS>(pt, pp, pk, g);
            ++j_tile;
            ++j_tot;
            if (++w == STAGES) { w = 0; e_phase ^= 1; }
          }
        }
        wgl::wg_mbar_wait(&full[r], f_phase);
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
        ++c_tot;
        if (c_tot - R_tot > KP) {
          wgl::wg_mbar_arrive(&empty[rel_s]);
          ++R_tot; rel_s = (rel_s + 1 == STAGES) ? 0 : rel_s + 1;
        }
        if (++r == STAGES) { r = 0; f_phase ^= 1; }
        itA = (r == 0) ? itA_base : itA + stepA;
        itB = (r == 0) ? itB_base : itB + stepB;
      }

      if constexpr (KP > 0) {
        warpgroup_wait<0>();
        warpgroup_fence_operand(acc);
      }
      while (R_tot < c_tot) {
        wgl::wg_mbar_arrive(&empty[rel_s]);
        ++R_tot; rel_s = (rel_s + 1 == STAGES) ? 0 : rel_s + 1;
      }

      CUTE_UNROLL
      for (int e = 0; e < kAcc; ++e)
        acc64[e] = (acc64[e] << 8) + (unsigned long long)(long long)(int)acc(e);
    }

    if constexpr (!mask_is_nodraw<RNG>::value) {
      if (a_perm) {
        const unsigned long long seed =
            ts1_seed_dev ? (unsigned long long)ts1_seed_dev[ts1_seed_off]
                         : ts1_seed;
        if constexpr (wgl_one_word_ts<RNG>::value) {
          wgl_ts1_tile<kAcc, 2>(mblk, seed, acc64, tCcD, m0, n0, M, N, Mhalf, cconst, bias, res, C, log2_div);
          continue;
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
        continue;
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
}

struct WglTmaArgs {
  const int8_t* A;
  const int8_t* B;
  const int64_t* cconst;
  int64_t* C;
  const int64_t* bias;
  const int64_t* res;
  int M, K, N, log2_div, Mhalf;
  unsigned long long ts1_seed;
  const long long* ts1_seed_dev;
  long long ts1_seed_off;
};

static auto wgl_tma_make_A(const int8_t* A, int M, int K, int nl) {
  Tensor mA = make_tensor(make_gmem_ptr(A), make_shape(M, K, nl),
                          make_stride((int64_t)K, Int<1>{}, (int64_t)M * K));
  auto s1 = tile_to_shape(GMMA::Layout_K_SW128_Atom<int8_t>{},
                          Shape<Int<128>, Int<WGL_BLK_K>, _1>{});
  return make_tma_copy(SM90_TMA_LOAD{}, mA, s1);
}

static auto wgl_tma_make_B(const int8_t* B, int N, int K, int lv) {
  Tensor mB = make_tensor(make_gmem_ptr(B), make_shape(N, K, lv),
                          make_stride((int64_t)K, Int<1>{}, (int64_t)N * K));
  auto s1 = tile_to_shape(GMMA::Layout_K_SW128_Atom<int8_t>{},
                          Shape<Int<WGL_NT>, Int<WGL_BLK_K>, _1>{});
  return make_tma_copy(SM90_TMA_LOAD{}, mB, s1);
}

using WglTmaA = decltype(wgl_tma_make_A(nullptr, 0, 0, 0));
using WglTmaB = decltype(wgl_tma_make_B(nullptr, 0, 0, 0));

template <class Tma, class Maker>
static Tma wgl_tma_cached(Maker mk, const int8_t* p, int d0, int d1, int d2) {
  struct Ent {
    const int8_t* p;
    int d0, d1, d2;
    std::optional<Tma> v;
  };
  static std::array<Ent, 16> cache{};
  static std::mutex mu;
  const size_t h = (((uintptr_t)p >> 8) ^ ((size_t)d0 * 31u) ^
                    ((size_t)d1 * 131u) ^ (size_t)d2) & 15u;
  std::lock_guard<std::mutex> lk(mu);
  Ent& e = cache[h];
  if (!(e.v && e.p == p && e.d0 == d0 && e.d1 == d1 && e.d2 == d2)) {
    e.p = p; e.d0 = d0; e.d1 = d1; e.d2 = d2;
    e.v.emplace(mk(p, d0, d1, d2));
  }
  return *e.v;
}

static int wgl_sm_count() {
  static const int sms = [] {
    int dev = 0, v = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) !=
            cudaSuccess ||
        v <= 0)
      return 132;
    return v;
  }();
  return sms;
}

template <class RNG, int LVLS, int KP>
static bool wgl_tma_launch(const WglTmaArgs &a, cudaStream_t stream) {
  constexpr int STAGES = 5;
  constexpr int WGS = 2;
  using Tile = wgl::WgTile<64 * WGS, WGL_NT, WGL_BLK_K, STAGES, WGS, true>;
  constexpr int smem_sz = Tile::smem_bytes() +
                          mask_smem<RNG>::words * sizeof(unsigned int) +
                          wgl::wg_ws_bar_bytes<STAGES>() + 128;
  static_assert(smem_sz <= 232448,
                "tma stage budget: STAGES exceeds the per-SM smem");
  static const bool smem_ok =
      wgl::wg_set_smem(gemm_s8limb_wgmma_tma_kernel<RNG, LVLS, STAGES, KP,
                                                    WglTmaA, WglTmaB, false>,
                       smem_sz);
  if (!smem_ok) return false;
  WglTmaA tmaA = wgl_tma_cached<WglTmaA>(wgl_tma_make_A, a.A, a.M, a.K, WGL_NL);
  WglTmaB tmaB = wgl_tma_cached<WglTmaB>(wgl_tma_make_B, a.B, a.N, a.K, LVLS);
  const int ntm = (a.M + (64 * WGS) - 1) / (64 * WGS);
  const int ntn = a.N / WGL_NT;
  const int total_tiles = ntm * ntn;
  const int sms = wgl_sm_count();
  const int nblks = total_tiles > sms ? sms : total_tiles;
  int swz_m = 0;
  if (a.M >= 2048 && a.N >= 14336 && ntm >= 16 &&
             ntn >= 112) {
    swz_m = 8;
  } else if (a.M >= 2048 && a.K >= 14336 && ntm >= 16) {
    swz_m = 4;
  }
  gemm_s8limb_wgmma_tma_kernel<RNG, LVLS, STAGES, KP, WglTmaA, WglTmaB, false>
      <<<dim3((unsigned)nblks), 256, smem_sz, stream>>>(
          tmaA, tmaB, a.cconst, a.C, a.bias, a.res, a.M, a.K, a.N, a.log2_div,
          a.Mhalf, ntm, ntn, 11, nullptr, 1, a.ts1_seed,
          a.ts1_seed_dev, a.ts1_seed_off, swz_m);
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) {
    fprintf(stderr,
            "wgmma linear tma launch failed (%s); declining to "
            "the non-tma route\n",
            cudaGetErrorString(e));
    return false;
  }
  return true;
}

template <class RNG, int LVLS>
static bool wgl_tma_dispatch(const WglTmaArgs &a, int kp,
                             cudaStream_t stream) {
  if (kp == 1)
    return wgl_tma_launch<RNG, LVLS, 1>(a, stream);
  if (kp == 2)
    return wgl_tma_launch<RNG, LVLS, 2>(a, stream);
  return false;
}

bool gemm_s8limb_wgmma_tma_try(
    const int8_t *A, const int8_t *B, const int64_t *cconst, int64_t *C,
    const int64_t *bias, const int64_t *res, int M, int K, int N,
    int lvls, int log2_div, int Mhalf, unsigned long long ts1_seed,
    const long long *ts1_seed_dev, long long ts1_seed_off,
    int kp, cudaStream_t stream) {
  if (lvls != 2 && lvls != 3) return false;
  const WglTmaArgs a{A,        B,        cconst,   C,
                     bias,     res,      M,        K,
                     N,        log2_div, Mhalf,    ts1_seed,
                     ts1_seed_dev, ts1_seed_off};
  bool ran = false;
  MASKEDML_MASK_DISPATCH((ran = (lvls == 2)
                                    ? wgl_tma_dispatch<RNGSEL, 2>(a, kp, stream)
                                    : wgl_tma_dispatch<RNGSEL, 3>(a, kp, stream)));
  return ran;
}

void gemm_s8limb_wgmma_tma_set_root(const unsigned int* rk) {
  MASKEDML_AES_ROOT_INSTALL(rk);
}
