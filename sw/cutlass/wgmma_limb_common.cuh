// wgmma instructions, barriers, and memory accesses for the GEMM kernels
#pragma once

#include <cstdio>

#include <cuda_runtime.h>

#include <cute/tensor.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/arch/cluster_sm90.hpp>

namespace wgl {
using namespace cute;

template <bool CG>
struct WgCopyAtom {
  using type = SM80_CP_ASYNC_CACHEALWAYS<uint128_t>;
};
template <>
struct WgCopyAtom<true> {
  using type = SM80_CP_ASYNC_CACHEGLOBAL<uint128_t>;
};

// wgmma instructions for each tile size
template <int NT>
struct WgAtom;
template <>
struct WgAtom<64> {
  using type = SM90_64x64x32_S32S8S8_SS_TN;
};
template <>
struct WgAtom<96> {
  using type = SM90_64x96x32_S32S8S8_SS_TN;
};
template <>
struct WgAtom<128> {
  using type = SM90_64x128x32_S32S8S8_SS_TN;
};

template <int TM_, int NT_, int BLK_K_, int STAGES_, int WGS_, bool CG_ = false>
struct WgTile {
  static constexpr int TM = TM_;
  static constexpr int NT = NT_;
  static constexpr int BLK_K = BLK_K_;
  static constexpr int STAGES = STAGES_;
  static constexpr int WGS = WGS_;
  static constexpr bool CG = CG_;
  static constexpr int THREADS = 128 * WGS;

  static_assert(STAGES >= 2, "WgTile: the ring needs at least 2 stages");
  static_assert(WGS == 1 || WGS == 2, "WgTile: 1 or 2 warpgroups per CTA");
  static_assert(TM == 64 * WGS, "WgTile: TM must be 64 per warpgroup");
  static_assert(BLK_K % 32 == 0, "WgTile: BLK_K must be a multiple of the "
                                 "wgmma k-extent");
  static_assert(TM % (THREADS / 8) == 0 && NT % (THREADS / 8) == 0,
                "WgTile: the copy thread layout must tile both operands");
  static_assert(BLK_K == 128, "WgTile: the SW128 atom and the 16 B x 8 copy "
                              "value layout assume BLK_K == 128");

  using AtomK = GMMA::Layout_K_SW128_Atom<int8_t>;
  using CopyAtom = typename WgCopyAtom<CG>::type;

  // Layouts of the tiles in shared memory
  static CUTE_HOST_DEVICE constexpr auto sA_layout() {
    return tile_to_shape(AtomK{}, Shape<Int<TM>, Int<BLK_K>, Int<STAGES>>{});
  }
  static CUTE_HOST_DEVICE constexpr auto sB_layout() {
    return tile_to_shape(AtomK{}, Shape<Int<NT>, Int<BLK_K>, Int<STAGES>>{});
  }

  static constexpr int kSmemA = TM * BLK_K * STAGES;
  static constexpr int kSmemB = NT * BLK_K * STAGES;
  static CUTE_HOST_DEVICE constexpr int smem_bytes() { return kSmemA + kSmemB; }

  static_assert((int)cosize(decltype(sA_layout()){}) == kSmemA,
                "WgTile: staged A cosize != TM*BLK_K*STAGES");
  static_assert((int)cosize(decltype(sB_layout()){}) == kSmemB,
                "WgTile: staged B cosize != NT*BLK_K*STAGES");

  static CUTE_HOST_DEVICE constexpr auto mma() {
    return make_tiled_mma(typename WgAtom<NT>::type{},
                          Layout<Shape<Int<WGS>, _1, _1>>{});
  }

  static CUTE_HOST_DEVICE constexpr auto cpy() {
    return make_tiled_copy(
        Copy_Atom<CopyAtom, int8_t>{},
        Layout<Shape<Int<THREADS / 8>, _8>, Stride<_8, _1>>{},
        Layout<Shape<_1, _16>>{});
  }
};

// cudaFuncSetAttribute with a check of its return code
template <class Fn>
static inline bool wg_set_smem(Fn fn, int bytes) {
  cudaError_t e = cudaFuncSetAttribute(
      (const void*)fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (e != cudaSuccess) {
    cudaGetLastError();
    fprintf(stderr,
            "wgmma: cudaFuncSetAttribute(%d B dynamic smem) "
            "failed (%s)\n",
            bytes, cudaGetErrorString(e));
    return false;
  }
  return true;
}

template <int ROWS, int BLK_K, class Cpy, class ThrC, class SmemT>
static CUTE_DEVICE void wg_stage_copy(Cpy const& cpy, ThrC const& tc,
                                      const int8_t* base, int ld, int ktile,
                                      SmemT const& sD, int w) {
  Tensor mg = make_tensor(make_gmem_ptr(base + (long long)ktile * BLK_K),
                          Shape<Int<ROWS>, Int<BLK_K>>{},
                          make_stride(ld, Int<1>{}));
  copy(cpy, tc.partition_S(mg), sD(_, _, _, w));
}

template <int NP>
static CUTE_DEVICE void wg_cursor_advance(int& pt, int& pp, int& pk, int g) {
  if (++pk == (pt + 1) * g) {
    pk = 0;
    if (++pp == NP) {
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

// Wait until the next tile is loaded
template <int PEND>
static CUTE_DEVICE void wg_ring_wait() {
  cp_async_wait<PEND>();
  __syncthreads();
}

template <int STAGES, int WGS, int KP>
CUTE_HOST_DEVICE constexpr int wg_pre() {
  return STAGES - 1 - KP - ((WGS == 2 && KP > 0) ? 1 : 0);
}

template <int STAGES, int WGS, int KP>
CUTE_HOST_DEVICE constexpr bool wg_ring_ok() {
  return wg_pre<STAGES, WGS, KP>() >= 1 && KP >= 0 && KP < STAGES;
}

static CUTE_DEVICE void wg_mbar_init(uint64_t* bar, uint32_t cnt) {
  uint32_t a = cute::cast_smem_ptr_to_uint(bar);
  asm volatile("mbarrier.init.shared::cta.b64 [%1], %0;\n" ::"r"(cnt), "r"(a)
               : "memory");
}

static CUTE_DEVICE void wg_mbar_fence_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

static CUTE_DEVICE void wg_mbar_wait(uint64_t* bar, uint32_t phase) {
  uint32_t a = cute::cast_smem_ptr_to_uint(bar);
  uint32_t ticks = 0x989680u;
  asm volatile(
      "{\n\t"
      ".reg .pred P1;\n\t"
      "LAB_WAIT:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n\t"
      "@P1 bra DONE;\n\t"
      "bra LAB_WAIT;\n\t"
      "DONE:\n\t"
      "}" ::"r"(a),
      "r"(phase), "r"(ticks)
      : "memory");
}

static CUTE_DEVICE void wg_mbar_arrive(uint64_t* bar) {
  uint32_t a = cute::cast_smem_ptr_to_uint(bar);
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(a)
               : "memory");
}

static CUTE_DEVICE void wg_mbar_arrive_cpasync(uint64_t* bar) {
  uint32_t a = cute::cast_smem_ptr_to_uint(bar);

  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(a)
               : "memory");
}

template <int STAGES>
CUTE_HOST_DEVICE constexpr int wg_ws_bar_bytes() {
  static_assert(2 * STAGES * 8 <= 1024, "barrier block exceeds its 1 KiB slot");
  return 1024;
}

// Copy of one tile into shared memory
template <class Tile>
CUTE_HOST_DEVICE constexpr auto wg_ws_cpy_prod() {
  return make_tiled_copy(
      Copy_Atom<typename WgCopyAtom<Tile::CG>::type, int8_t>{},
      Layout<Shape<_16, _8>, Stride<_8, _1>>{}, Layout<Shape<_1, _16>>{});
}

static CUTE_DEVICE void wg_mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  uint32_t a = cute::cast_smem_ptr_to_uint(bar);
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(
                   a),
               "r"(bytes)
               : "memory");
}

static CUTE_DEVICE bool wg_tma_elect() {
  return (threadIdx.x < 32) && cute::elect_one_sync();
}

template <int STAGES, int KP>
CUTE_HOST_DEVICE constexpr int wg_pre_tma() {
  return STAGES - 1 - KP;
}

static CUTE_DEVICE int8_t* wg_smem_align128(int8_t* p) {
  const uint32_t u = cute::cast_smem_ptr_to_uint(p);
  return p + ((128u - (u & 127u)) & 127u);
}

}  // namespace wgl
