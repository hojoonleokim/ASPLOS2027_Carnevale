// Linear layers with two limb levels whose inner dimension is divided among several thread blocks (H100)
#include "aes_root.cuh"
#include "trunc_ts.cuh"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>

#include <cuda_runtime.h>

#include <cute/tensor.hpp>
#include <cute/atom/mma_atom.hpp>

#include "wgmma_limb_common.cuh"

using namespace cute;

namespace tsw1 {
#if !defined(TSW_RNG_KIND)
#error "tsw_wgmma_splitk.cu: TSW_RNG_KIND must be defined (1 = Philox, 2 = ChaCha20 inline)"
#elif TSW_RNG_KIND == 1
using TswRng = PhiloxStream;
#elif TSW_RNG_KIND == 2
using TswRng = ChaChaStream;
#else
#error "tsw_wgmma_splitk.cu: TSW_RNG_KIND must be 1 (Philox) or 2 (ChaCha20 inline)"
#endif

static constexpr int WGL_NT = 128;
static constexpr int WGL_BLK_K = 128;
static constexpr int WGL_NL = 8;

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
static CUTE_DEVICE void lin_cursor_advance_sk(int& pt, int& pp, int& pk, int glo, int ghi) {
  if (++pk == ghi) {
    pk = glo;
    const int np = (pt + 1 < LVLS) ? (pt + 1) : LVLS;
    if (++pp == np) {
      pp = 0;
      --pt;
    }
  }
  if (pt < 0) {
    pt = 0;
    pp = 0;
    pk = glo;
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

template <class RNG, int LVLS, int STAGES, int WGS, int KP, bool CG>
__global__ void __launch_bounds__(128 * WGS)
    gemm_s8limb_wgmma_splitk_kernel(const int8_t *A, const int8_t *B,
                                    int M, int K, int N, int ntm, int ntn, int gsw,
                                    unsigned long long *planes, int sk) {
  using Tile = wgl::WgTile<64 * WGS, WGL_NT, WGL_BLK_K, STAGES, WGS, CG>;
  constexpr int TM = 64 * WGS;
  constexpr int PRE = wgl::wg_pre<STAGES, WGS, KP>();
  constexpr bool WAR2 = (KP == 0);
  static_assert(wgl::wg_ring_ok<STAGES, WGS, KP>(), "illegal ring geometry");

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
  const int sk_per = (g + sk - 1) / sk;
  const int glo = (int)blockIdx.z * sk_per;
  const int ghi = (glo + sk_per < g) ? (glo + sk_per) : g;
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

  int pt = WGL_NL - 1, pp = 0, pk = glo, w = 0, r = 0;
  CUTE_UNROLL
  for (int s = 0; s < PRE; ++s) {
    lin_stage_copy_pred<TM, WGL_BLK_K>(cpz, tcz, Abase, K,
                                       (pt - pp) * Mg + pk, tAsA, w, tApA);
    wgl::wg_stage_copy<WGL_NT, WGL_BLK_K>(cpy, tca, Bbase, K, pp * Ng + pk,
                                          tBsB, w);
    cp_async_fence();
    lin_cursor_advance_sk<LVLS>(pt, pp, pk, glo, ghi);
    w = (w + 1 == STAGES) ? 0 : w + 1;
  }

  unsigned long long acc64[kAcc];
  CUTE_UNROLL
  for (int e = 0; e < kAcc; ++e) acc64[e] = 0ull;

  for (int t = WGL_NL - 1; t >= 0; --t) {
    const int np = (t + 1 < LVLS) ? (t + 1) : LVLS;
    const int ntiles = np * (ghi - glo);
    clear(acc);

    for (int kt = 0; kt < ntiles; ++kt) {
      if constexpr (WAR2) __syncthreads();
      lin_stage_copy_pred<TM, WGL_BLK_K>(cpz, tcz, Abase, K,
                                         (pt - pp) * Mg + pk, tAsA, w, tApA);
      wgl::wg_stage_copy<WGL_NT, WGL_BLK_K>(cpy, tca, Bbase, K, pp * Ng + pk,
                                            tBsB, w);
      cp_async_fence();
      lin_cursor_advance_sk<LVLS>(pt, pp, pk, glo, ghi);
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

  unsigned long long *plane = planes + (size_t)blockIdx.z * (size_t)M * (size_t)N;
  CUTE_UNROLL
  for (int e = 0; e < kAcc; ++e) {
    const int row = m0 + get<0>(tCcD(e));
    const int n = n0 + get<1>(tCcD(e));
    if (row >= M) continue;
    unsigned long long v = acc64[e];
    plane[(long long)row * N + n] = v;
  }
}

template <class RNG>
__global__ void __launch_bounds__(256) nonllm_f4_splitk_finalize_kernel(
    const unsigned long long *__restrict__ planes, int nplanes, const int64_t *cconst, int64_t *C,
    const int64_t *bias, const int64_t *res, int M, int N, int Mhalf, int log2_div,
    unsigned long long ts1_seed, const long long *ts1_seed_dev, long long ts1_seed_off) {
  MaskBlock<RNG> mblk;
  const long long stride = (long long)Mhalf * N;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const bool one_word = log2_div >= 1 && log2_div <= ts::TS1_MAX_K;
  const unsigned long long seed =
      ts1_seed_dev ? (unsigned long long)ts1_seed_dev[ts1_seed_off] : ts1_seed;
  unsigned int mw = 0u;
  if (one_word) {
    __shared__ unsigned int s_mw[mask_fill_words<RNG, 1, 256>::value];
    const long long left = stride - (long long)blockIdx.x * 256;
    mask_cta_fill<RNG, 1, 256>(s_mw, mblk, seed, (unsigned long long)blockIdx.x, left < 256 ? (int)left : 256);
    mw = s_mw[threadIdx.x];
  }
  if (idx >= stride) return;
  const int n = (int)(idx % N);
  const int g0 = (int)(idx / N);
  const long long r0 = (long long)((g0 >> 3) * 16 + (g0 & 7)) * N + n;
  const long long r1 = r0 + 8LL * (long long)N;
  const size_t plane = (size_t)M * (size_t)N;
  unsigned long long s0 = 0ull, s1 = 0ull;
  for (int z = 0; z < nplanes; ++z) {
    s0 += planes[(size_t)z * plane + (size_t)r0];
    s1 += planes[(size_t)z * plane + (size_t)r1];
  }
  const unsigned long long cc = (unsigned long long)__ldg(cconst + n);
  long long q0, q1;
  if (one_word) {
    unsigned long long a0, a1;
    ts::ts1_biased(mw, s0 + cc, s1 + cc, log2_div, &a0, &a1);
    q0 = (long long)a0;
    q1 = (long long)a1;
  } else {
    ts::ts_biased_pair<RNG>(mblk, seed, (unsigned long long)idx, s0 + cc, s1 + cc, log2_div, &q0, &q1);
  }
  if (bias != nullptr)
    q0 = (long long)((unsigned long long)q0 + (unsigned long long)__ldg(bias + n));
  if (res != nullptr) {
    q0 = (long long)((unsigned long long)q0 + (unsigned long long)__ldg(res + idx));
    q1 = (long long)((unsigned long long)q1 + (unsigned long long)__ldg(res + idx + stride));
  }
  C[idx] = q0;
  C[idx + stride] = q1;
}

static int splitk_count(int K, int sk) {
  if (sk <= 1 || K <= 0 || (K % WGL_BLK_K) != 0) return 0;
  const int g = K / WGL_BLK_K;
  const int per = (g + sk - 1) / sk;
  return (g + per - 1) / per;
}

template <int KP>
static int launch_splitk(
    const int8_t* A, const int8_t* B, const int64_t* cc, int64_t* out,
    const int64_t* bias, const int64_t* res,
    int M, int K, int N, int log2_div, int sk, int gsw,
    unsigned long long seed, const long long* seeds, long long seed_offset,
    void* workspace, long long workspace_bytes, cudaStream_t stream) {
  const int sk_eff = splitk_count(K, sk);
  if (sk_eff <= 0) return -1;
  const long long need = (long long)sk_eff * (long long)M * (long long)N * 8LL;
  if (!workspace || workspace_bytes < need) return -5;
  using Tile = wgl::WgTile<64 * 2, WGL_NT, WGL_BLK_K, 5, 2, true>;
  constexpr int smem = Tile::smem_bytes() + mask_smem<TswRng>::words * (int)sizeof(unsigned int);
  static const bool ready = wgl::wg_set_smem(
      gemm_s8limb_wgmma_splitk_kernel<TswRng, 2, 5, 2, KP, true>, smem);
  if (!ready) return -2;
  const int TM = 64 * 2;
  const int ntm = (M + TM - 1) / TM;
  const int ntn = (N + WGL_NT - 1) / WGL_NT;
  unsigned long long* planes = reinterpret_cast<unsigned long long*>(workspace);
  gemm_s8limb_wgmma_splitk_kernel<TswRng, 2, 5, 2, KP, true>
      <<<dim3((unsigned)(ntm * ntn), 1u, (unsigned)sk_eff), 128 * 2, smem, stream>>>(
          A, B, M, K, N, ntm, ntn, gsw, planes, sk);
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return (int)e;
  const long long pairs = (long long)(M / 2) * (long long)N;
  constexpr int fin_smem = mask_smem<TswRng>::words * (int)sizeof(unsigned int);
  nonllm_f4_splitk_finalize_kernel<TswRng>
      <<<dim3((unsigned)((pairs + 255) / 256)), 256, fin_smem, stream>>>(
          planes, sk_eff, cc, out, bias, res, M, N, M / 2, log2_div, seed, seeds, seed_offset);
  return (int)cudaGetLastError();
}

extern "C" int tsw_launch(
    const int8_t* A, const int8_t* B, const int64_t* cc, int64_t* out,
    const int64_t* bias, const int64_t* res,
    int M, int K, int N, int log2_div, int kp, int sk, int gsw,
    unsigned long long seed, const long long* seeds, long long seed_offset,
    void* workspace, long long workspace_bytes, void* stream_ptr) {
  if (!A || !B || !cc || !out || M <= 0 || (M % 16) != 0 || K <= 0 || (K % 128) != 0 || N <= 0 || sk < 2 || gsw < 1) return -1;
  if ((N % WGL_NT) != 0 || log2_div < 1 || log2_div > 62) return -1;
  if (kp != 0 && kp != 1) return -3;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
  if (kp == 0)
    return launch_splitk<0>(A, B, cc, out, bias, res, M, K, N, log2_div, sk, gsw, seed, seeds, seed_offset, workspace, workspace_bytes, st);
  return launch_splitk<1>(A, B, cc, out, bias, res, M, K, N, log2_div, sk, gsw, seed, seeds, seed_offset, workspace, workspace_bytes, st);
}

}  // namespace tsw1

MASKEDML_AES_ROOT_DEFINE

extern "C" int tsw_set_root_hex(const char* hex) {  // 32 hexadecimal digits
  if (!hex || strlen(hex) != 32) return -1;
  unsigned char key[16];
  for (int i = 0; i < 16; ++i) {
    unsigned int byte;
    if (sscanf(hex + 2 * i, "%2x", &byte) != 1) return -1;
    key[i] = (unsigned char)byte;
  }
  unsigned int rk[44];
  maskedml_aes::aes128_expand_key(key, rk);
  maskedml_aes_set_root(rk);
  return 0;
}
