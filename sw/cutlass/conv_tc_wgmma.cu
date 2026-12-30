// Convolutions on Tensor Cores (H100)
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "aes_root.cuh"
#include "mask_stream.cuh"
#include "trunc_ts.cuh"

#include "nonllm_tc_common.cuh"
#include "conv_tc_api.cuh"

namespace nonllm_tc {
void conv_tc_install_aes_root(const unsigned int* rk) {
  MASKEDML_AES_ROOT_INSTALL(rk);
}
}  // namespace nonllm_tc

namespace nonllm_tc {
// Limbs 0 to 3 of four 32-bit words
__device__ __forceinline__ void transpose_4x4_bytes(
    u32 w0, u32 w1, u32 w2, u32 w3,
    u32& l0, u32& l1, u32& l2, u32& l3) {
  const u32 a0 = __byte_perm(w0, w1, 0x5140u);
  const u32 a1 = __byte_perm(w2, w3, 0x5140u);
  l0 = __byte_perm(a0, a1, 0x5410u);
  l1 = __byte_perm(a0, a1, 0x7632u);
  const u32 b0 = __byte_perm(w0, w1, 0x7362u);
  const u32 b1 = __byte_perm(w2, w3, 0x7362u);
  l2 = __byte_perm(b0, b1, 0x5410u);
  l3 = __byte_perm(b0, b1, 0x7632u);
}

__device__ __forceinline__ void unpack_4u64_to_8u32(
    u64 v0, u64 v1, u64 v2, u64 v3, u32 (&L)[8]) {
  transpose_4x4_bytes(
      static_cast<u32>(v0), static_cast<u32>(v1),
      static_cast<u32>(v2), static_cast<u32>(v3),
      L[0], L[1], L[2], L[3]);
  transpose_4x4_bytes(
      static_cast<u32>(v0 >> 32), static_cast<u32>(v1 >> 32),
      static_cast<u32>(v2 >> 32), static_cast<u32>(v3 >> 32),
      L[4], L[5], L[6], L[7]);
}

__device__ __forceinline__ u8* align256_smem(u8* p) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  const uint32_t pad  = (256u - (addr & 255u)) & 255u;
  return p + pad;
}

template <int BYTES, int NTHREADS>
__device__ __forceinline__ void cp_async_tile(
    void* smem_dst, const void* gmem_src, int tid) {
  static_assert(BYTES % 16 == 0, "BYTES must be multiple of 16");
  constexpr int N16 = BYTES / 16;
  u8* dst = reinterpret_cast<u8*>(smem_dst);
  const u8* src = reinterpret_cast<const u8*>(gmem_src);
  #pragma unroll
  for (int i = tid; i < N16; i += NTHREADS) {
    cp_async_16b_uncond(dst + i * 16, src + i * 16);
  }
}

template <int BYTES>
__device__ __forceinline__ void cp_async_tile_128t(
    void* smem_dst, const void* gmem_src, int tid) {
  cp_async_tile<BYTES, 128>(smem_dst, gmem_src, tid);
}

__device__ __forceinline__ bool in_is_vec128_nhwc(const Tensor4DView& x) {
  return (x.sC == 1)
      && ((reinterpret_cast<uintptr_t>(x.ptr) & 15u) == 0u)
      && ((x.sN & 1) == 0) && ((x.sH & 1) == 0) && ((x.sW & 1) == 0);
}

template <class KernelFn>
static inline void ensure_dyn_smem(KernelFn fn, int bytes) {
  if (bytes > 48 * 1024 &&
      cudaFuncSetAttribute(
          reinterpret_cast<const void*>(fn),
          cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess)
    throw std::runtime_error("convolution: the GPU has too little shared memory");
}

template <class RNG>
static inline int total_dyn_smem_bytes(int tile_bytes) {
  const int mask_bytes = mask_smem<RNG>::words * static_cast<int>(sizeof(unsigned int));
  return mask_bytes + 256 + tile_bytes;
}

template <class RNG>
struct conv_is_hwfifo { static constexpr bool value = false; };
#ifdef MASKEDML_ENABLE_HWFIFO
template <>
struct conv_is_hwfifo<HwFifoStream> { static constexpr bool value = true; };
#endif

template <class RNG, int G>
struct conv_run_on {
  static constexpr bool value = !mask_philox_stream<RNG>::value && !mask_group_gain<RNG, G>::value
                                && !conv_is_hwfifo<RNG>::value;
};

template <class RNG>
__device__ __forceinline__ void conv_ts1_pair(const MaskBlock<RNG>& mblk, u64 seed, u64 key, u64 x0, u64 x1, int k,
                                              u64* q0, u64* q1) {
  RNG st;
  mask_init(&st, mblk, seed, key, 0);
  ts::ts1_biased_st(&st, x0, x1, k, q0, q1);
}

template <class RNG, int CO_TILE>
__global__ void __launch_bounds__(128)
conv_prep_w_ss_u8_kernel(
    Filter4DView w, int CO, int CI, int FH, int FW,
    u8* __restrict__ w_packed,
    u64 seed_r, const int64_t* __restrict__ sd, int64_t sbase,
    bool flip_hw) {
  MaskBlock<RNG> mblk;
  if (sd) seed_r = static_cast<u64>(sd[sbase + 0]);

  const int K = CI * FH * FW;
  const int K_tiles = (K + 31) >> 5;
  const int CO_tiles = (CO + CO_TILE - 1) / CO_TILE;
  const int k8_per_row = K_tiles << 2; // 4 groups of 8 per k32 tile
  const int total_g = (CO_tiles * CO_TILE) * k8_per_row;

  using GRng = typename std::conditional<mask_philox_stream<RNG>::value,
      maskedml_philox::PhiloxStreamG<2, true>, mask_group_t<RNG, 8>>::type;
  const auto gmblk = mask_group_blk<GRng, RNG>::get(mblk);
  const int tile_plane_bytes = (2 * CO_TILE) * 32;
  const int tile_bytes = 8 * tile_plane_bytes;

  const int g = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= total_g) return;

  const int co_idx = g / k8_per_row;
  const int k8     = g % k8_per_row;
  const int k_base = k8 << 3;
  const int co_t   = co_idx / CO_TILE;
  const int co_loc = co_idx - co_t * CO_TILE;
  const int kt     = k_base >> 5;
  const int k_loc  = k_base & 31; // 0, 8, 16, or 24

  GRng st;
  const u64 e0 = static_cast<u64>(g) << 3;
  mask_init_aligned(&st, gmblk, seed_r, e0);

  u64 wp0[8], wp1[8];
  const bool co_ok = (co_idx < CO);
  const int64_t co0_off = static_cast<int64_t>(co_idx) * w.sCO;
  const int64_t co1_off = static_cast<int64_t>(CO + co_idx) * w.sCO;

  #pragma unroll
  for (int u = 0; u < 8; ++u) {
    u64 r_on = 0ULL;
    if constexpr (conv_run_on<RNG, 8>::value) {
      r_on = random_u64(&st);
    } else if constexpr (!conv_is_hwfifo<RNG>::value) {
      if (u > 0) mask_next_index(&st, gmblk, seed_r, e0 + u);
    }
    const int k = k_base + u;
    if (co_ok && k < K) {
      const int tap = k / CI;
      const int ci  = k - tap * CI;
      const int fh  = tap / FW;
      const int fw  = tap - fh * FW;
      const int r_fh = flip_hw ? (FH - 1 - fh) : fh;
      const int r_fw = flip_hw ? (FW - 1 - fw) : fw;
      const int64_t k_off = static_cast<int64_t>(ci) * w.sCI
                          + static_cast<int64_t>(r_fh) * w.sFH
                          + static_cast<int64_t>(r_fw) * w.sFW;
      const u64 v0 = static_cast<u64>(w.ptr[co0_off + k_off]);
      const u64 v1 = static_cast<u64>(w.ptr[co1_off + k_off]);
      u64 r;
      if constexpr (conv_run_on<RNG, 8>::value) r = r_on;
      else                                      r = random_u64(&st);
      wp0[u] = opaque_add_u64(v0, r);
      wp1[u] = opaque_sub_u64(v1, r);
    } else {
      wp0[u] = 0ULL;
      wp1[u] = 0ULL;
    }
  }

  u8* tile_base = w_packed + (static_cast<size_t>(co_t) * K_tiles + kt) * tile_bytes;

  {
    u32 L0[8], L1[8];
    unpack_4u64_to_8u32(wp0[0], wp0[1], wp0[2], wp0[3], L0);
    unpack_4u64_to_8u32(wp1[0], wp1[1], wp1[2], wp1[3], L1);
    const int off0 = swiz32_byte_off(co_loc, k_loc);
    const int off1 = swiz32_byte_off(co_loc + CO_TILE, k_loc);
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
      *reinterpret_cast<u32*>(tile_base + l * tile_plane_bytes + off0) = L0[l];
      *reinterpret_cast<u32*>(tile_base + l * tile_plane_bytes + off1) = L1[l];
    }
  }
  {
    u32 L0[8], L1[8];
    unpack_4u64_to_8u32(wp0[4], wp0[5], wp0[6], wp0[7], L0);
    unpack_4u64_to_8u32(wp1[4], wp1[5], wp1[6], wp1[7], L1);
    const int off0 = swiz32_byte_off(co_loc, k_loc + 4);
    const int off1 = swiz32_byte_off(co_loc + CO_TILE, k_loc + 4);
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
      *reinterpret_cast<u32*>(tile_base + l * tile_plane_bytes + off0) = L0[l];
      *reinterpret_cast<u32*>(tile_base + l * tile_plane_bytes + off1) = L1[l];
    }
  }
}

// 3x3 convolution with masked weights

template <int CI_SPEC, int NTHREADS = 128>
__device__ __forceinline__ void stage_patch_to_sX8(
    u32* __restrict__ sX8, Tensor4DView x,
    int b_idx, int oh0, int ow0, int H, int W, int tid) {
  constexpr int PATCH_H = 10;
  constexpr int PIX = PATCH_H * 10;
  constexpr int W4 = CI_SPEC / 4; // 4, 8, or 16
  constexpr int TOTAL_G = PIX * W4;
  const int64_t x_b_off = static_cast<int64_t>(b_idx) * x.sN;
  const bool nhwc = (x.sC == 1);
  const bool vec128 = in_is_vec128_nhwc(x);

  for (int idx = tid; idx < TOTAL_G; idx += NTHREADS) {
    int p, w4;
    if (nhwc) {
      p  = idx / W4;
      w4 = idx - p * W4;
    } else {
      w4 = idx / PIX;
      p  = idx - w4 * PIX;
    }
    const int py = p / 10;
    const int px = p - py * 10;
    const int ih = oh0 - 1 + py;
    const int iw = ow0 - 1 + px;

    u64 v0 = 0ULL, v1 = 0ULL, v2 = 0ULL, v3 = 0ULL;
    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
      const int ci0 = w4 << 2;
      const int64_t base = x_b_off + static_cast<int64_t>(ih) * x.sH
                         + static_cast<int64_t>(iw) * x.sW
                         + static_cast<int64_t>(ci0) * x.sC;
      if (vec128) {
        const ulonglong2 q0 = *reinterpret_cast<const ulonglong2*>(x.ptr + base);
        const ulonglong2 q1 = *reinterpret_cast<const ulonglong2*>(x.ptr + base + 2);
        v0 = q0.x; v1 = q0.y; v2 = q1.x; v3 = q1.y;
      } else {
        v0 = static_cast<u64>(x.ptr[base]);
        v1 = static_cast<u64>(x.ptr[base + x.sC]);
        v2 = static_cast<u64>(x.ptr[base + 2 * x.sC]);
        v3 = static_cast<u64>(x.ptr[base + 3 * x.sC]);
      }
    }
    if constexpr (CI_SPEC == 32) {
      const int sw = w4 ^ (p & 4);
      u32 l0, l1, l2, l3;
      transpose_4x4_bytes(static_cast<u32>(v0), static_cast<u32>(v1),
                          static_cast<u32>(v2), static_cast<u32>(v3), l0, l1, l2, l3);
      sX8[(0 * PIX + p) * 8 + sw] = l0;
      sX8[(1 * PIX + p) * 8 + sw] = l1;
      sX8[(2 * PIX + p) * 8 + sw] = l2;
      sX8[(3 * PIX + p) * 8 + sw] = l3;
      transpose_4x4_bytes(static_cast<u32>(v0 >> 32), static_cast<u32>(v1 >> 32),
                          static_cast<u32>(v2 >> 32), static_cast<u32>(v3 >> 32), l0, l1, l2, l3);
      sX8[(4 * PIX + p) * 8 + sw] = l0;
      sX8[(5 * PIX + p) * 8 + sw] = l1;
      sX8[(6 * PIX + p) * 8 + sw] = l2;
      sX8[(7 * PIX + p) * 8 + sw] = l3;
    } else {
      u32 L[8];
      unpack_4u64_to_8u32(v0, v1, v2, v3, L);
      if constexpr (CI_SPEC == 16) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
          sX8[(l * PIX + p) * 4 + w4] = L[l];
        }
      } else if constexpr (CI_SPEC == 64) {
        const int ch = w4 >> 3;
        const int wl = w4 & 7;
        const int sw = wl ^ (p & 4);
        u32* sX8_ch = sX8 + ch * (8 * PIX * 8);
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
          sX8_ch[(l * PIX + p) * 8 + sw] = L[l];
        }
      }
    }
  }
}

template <int NTHREADS = 128>
__device__ __forceinline__ void stage_patch_ci64_half_to_sX8(
    u32* __restrict__ sX8, Tensor4DView x,
    int b_idx, int oh0, int ow0, int H, int W, int ch_half, int tid) {
  constexpr int PATCH_H = 10;
  constexpr int PIX = PATCH_H * 10;
  constexpr int W4 = 8; // 32 channels / 4
  constexpr int TOTAL_G = PIX * W4;
  const int64_t x_b_off = static_cast<int64_t>(b_idx) * x.sN;
  const bool nhwc = (x.sC == 1);
  const bool vec128 = in_is_vec128_nhwc(x);
  const int ci_base = ch_half << 5;

  for (int idx = tid; idx < TOTAL_G; idx += NTHREADS) {
    int p, w4;
    if (nhwc) {
      p  = idx / W4;
      w4 = idx - p * W4;
    } else {
      w4 = idx / PIX;
      p  = idx - w4 * PIX;
    }
    const int py = p / 10;
    const int px = p - py * 10;
    const int ih = oh0 - 1 + py;
    const int iw = ow0 - 1 + px;

    u64 v0 = 0ULL, v1 = 0ULL, v2 = 0ULL, v3 = 0ULL;
    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
      const int ci0 = ci_base + (w4 << 2);
      const int64_t base = x_b_off + static_cast<int64_t>(ih) * x.sH
                         + static_cast<int64_t>(iw) * x.sW
                         + static_cast<int64_t>(ci0) * x.sC;
      if (vec128) {
        const ulonglong2 q0 = *reinterpret_cast<const ulonglong2*>(x.ptr + base);
        const ulonglong2 q1 = *reinterpret_cast<const ulonglong2*>(x.ptr + base + 2);
        v0 = q0.x; v1 = q0.y; v2 = q1.x; v3 = q1.y;
      } else {
        v0 = static_cast<u64>(x.ptr[base]);
        v1 = static_cast<u64>(x.ptr[base + x.sC]);
        v2 = static_cast<u64>(x.ptr[base + 2 * x.sC]);
        v3 = static_cast<u64>(x.ptr[base + 3 * x.sC]);
      }
    }
    const int sw = w4 ^ (p & 4);
    u32 l0, l1, l2, l3;
    transpose_4x4_bytes(static_cast<u32>(v0), static_cast<u32>(v1),
                        static_cast<u32>(v2), static_cast<u32>(v3), l0, l1, l2, l3);
    sX8[(0 * PIX + p) * 8 + sw] = l0;
    sX8[(1 * PIX + p) * 8 + sw] = l1;
    sX8[(2 * PIX + p) * 8 + sw] = l2;
    sX8[(3 * PIX + p) * 8 + sw] = l3;
    transpose_4x4_bytes(static_cast<u32>(v0 >> 32), static_cast<u32>(v1 >> 32),
                        static_cast<u32>(v2 >> 32), static_cast<u32>(v3 >> 32), l0, l1, l2, l3);
    sX8[(4 * PIX + p) * 8 + sw] = l0;
    sX8[(5 * PIX + p) * 8 + sw] = l1;
    sX8[(6 * PIX + p) * 8 + sw] = l2;
    sX8[(7 * PIX + p) * 8 + sw] = l3;
  }
}

__device__ __forceinline__ void stage_patch10x10_ci3_to_sA(
    u8* __restrict__ sA, u64* __restrict__ sX, Tensor4DView x,
    int b_idx, int oh0, int ow0, int H, int W, int tid) {
  const int64_t x_b_off = static_cast<int64_t>(b_idx) * x.sN;
  for (int idx = tid; idx < 300; idx += 128) {
    const int p  = idx / 3;
    const int ci = idx - p * 3;
    const int py = p / 10;
    const int px = p - py * 10;
    const int ih = oh0 - 1 + py;
    const int iw = ow0 - 1 + px;
    u64 v = 0ULL;
    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
      v = static_cast<u64>(x.ptr[
          x_b_off + static_cast<int64_t>(ci) * x.sC
        + static_cast<int64_t>(ih) * x.sH
        + static_cast<int64_t>(iw) * x.sW]);
    }
    sX[idx] = v;
  }
  __syncthreads();

  const int k4 = tid & 7;
  const int m_tid = tid >> 3;
  const int k_base = k4 << 2;
  u32 meta = 0u;
  #pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int kk = k_base + u;
    u32 byte_m = 0xFFu;
    if (kk < 27) {
      const int tap = kk / 3;
      const int ci  = kk - tap * 3;
      const int fh  = tap / 3;
      const int fw  = tap - fh * 3;
      byte_m = static_cast<u32>((fh << 4) | (fw << 2) | ci);
    }
    meta |= (byte_m << (u << 3));
  }
  #pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int m = m_tid + (it << 4);
    const int oh_l = m >> 3;
    const int ow_l = m & 7;
    u64 v[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const u32 bm = (meta >> (u << 3)) & 0xFFu;
      if (bm != 0xFFu) {
        const int fh = static_cast<int>((bm >> 4) & 3u);
        const int fw = static_cast<int>((bm >> 2) & 3u);
        const int ci = static_cast<int>(bm & 3u);
        const int p = (oh_l + fh) * 10 + (ow_l + fw);
        v[u] = sX[p * 3 + ci];
      }
    }
    u32 L[8];
    unpack_4u64_to_8u32(v[0], v[1], v[2], v[3], L);
    const int off = swiz32_byte_off(m, k_base);
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
      *reinterpret_cast<u32*>(sA + l * 2048 + off) = L[l];
    }
  }
}

template <int CI_SPEC>
__device__ __forceinline__ void load_rA_from_sX8_patch(
    u32 (&a)[4], const u32* __restrict__ sX8, int kt, int limb, int wg_tid, int row_off = 0) {
  constexpr int PATCH_H = 10;
  constexpr int PIX = PATCH_H * 10;
  const int warp = wg_tid >> 5;
  const int lane = wg_tid & 31;
  const int g    = lane >> 2;
  const int t    = lane & 3;
  const int row_base = row_off + (warp << 1);

  if constexpr (CI_SPEC == 16) {
    const int tap0 = kt << 1;
    const int fh0  = tap0 / 3;
    const int fw0  = tap0 - fh0 * 3;
    const int p0_a = (row_base + fh0) * 10 + (g + fw0);
    const int p1_a = p0_a + 10;
    const u32* pl  = sX8 + limb * (PIX * 4);
    a[0] = pl[p0_a * 4 + t];
    a[1] = pl[p1_a * 4 + t];
    const int tap1 = tap0 + 1;
    if (tap1 < 9) {
      const int fh1  = tap1 / 3;
      const int fw1  = tap1 - fh1 * 3;
      const int p0_b = (row_base + fh1) * 10 + (g + fw1);
      const int p1_b = p0_b + 10;
      a[2] = pl[p0_b * 4 + t];
      a[3] = pl[p1_b * 4 + t];
    } else {
      a[2] = 0u;
      a[3] = 0u;
    }
  } else if constexpr (CI_SPEC == 32) {
    const int fh = kt / 3;
    const int fw = kt - fh * 3;
    const int p0 = (row_base + fh) * 10 + (g + fw);
    const int p1 = p0 + 10;
    const u32* pl = sX8 + limb * (PIX * 8);
    const int sw0_0 = t ^ (p0 & 4);
    const int sw1_0 = (t + 4) ^ (p0 & 4);
    const int sw0_1 = t ^ (p1 & 4);
    const int sw1_1 = (t + 4) ^ (p1 & 4);
    a[0] = pl[p0 * 8 + sw0_0];
    a[1] = pl[p1 * 8 + sw0_1];
    a[2] = pl[p0 * 8 + sw1_0];
    a[3] = pl[p1 * 8 + sw1_1];
  } else if constexpr (CI_SPEC == 64) {
    const int tap = kt >> 1;
    const int ch  = kt & 1;
    const int fh  = tap / 3;
    const int fw  = tap - fh * 3;
    const int p0  = (row_base + fh) * 10 + (g + fw);
    const int p1  = p0 + 10;
    const u32* pl = sX8 + ch * (8 * PIX * 8) + limb * (PIX * 8);
    const int sw0_0 = t ^ (p0 & 4);
    const int sw1_0 = (t + 4) ^ (p0 & 4);
    const int sw0_1 = t ^ (p1 & 4);
    const int sw1_1 = (t + 4) ^ (p1 & 4);
    a[0] = pl[p0 * 8 + sw0_0];
    a[1] = pl[p1 * 8 + sw0_1];
    a[2] = pl[p0 * 8 + sw1_0];
    a[3] = pl[p1 * 8 + sw1_1];
  }
}

template <int CI_SPEC>
__device__ __forceinline__ void load_rA_from_sX8(
    u32 (&a)[4], const u32* __restrict__ sX8, int kt, int limb, int tid) {
  load_rA_from_sX8_patch<CI_SPEC>(a, sX8, kt, limb, tid, 0);
}

template <int CI_SPEC, int NTHREADS = 128>
__device__ __forceinline__ void run_kloop_3x3_sX8_ss_n32_preloaded(
    u32 (&S)[8][16], const u32* __restrict__ sX8,
    u8* __restrict__ sB0, u8* __restrict__ sB1,
    const u8* __restrict__ w_co_base, int K_tiles,
    int tid, int wg_tid, int row_off) {
  const uint64_t desc_b_base0 = make_desc_sw32(sB0);
  const uint64_t desc_b_base1 = make_desc_sw32(sB1);

  #pragma unroll 1
  for (int kt = 0; kt < K_tiles; ++kt) {
    const int cur = kt & 1;
    const uint64_t desc_b_cur = (cur == 0) ? desc_b_base0 : desc_b_base1;
    u8* sB_nxt = (cur == 0) ? sB1 : sB0;

    if (kt + 1 < K_tiles) {
      cp_async_tile<8192, NTHREADS>(sB_nxt, w_co_base + static_cast<size_t>(kt + 1) * 8192, tid);
      cp_async_commit();
    }

    u32 rA[2][4];
    #pragma unroll
    for (int dd = 0; dd < 8; ++dd) fence_regs(S[dd]);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int buf = i & 1;
      if (i >= 2) wg_wait<1>();
      load_rA_from_sX8_patch<CI_SPEC>(rA[buf], sX8, kt, i, wg_tid, row_off);
      fence_rA(rA[buf]);
      wg_arrive();
      #pragma unroll
      for (int j = 0; j < 8 - i; ++j) {
        wgmma_64x32x32_u8u8_rs(S[i + j], rA[buf], desc_b_cur + static_cast<uint64_t>(j * 64), ScaleOut::One);
      }
      wg_commit();
    }
    wg_wait<0>();
    #pragma unroll
    for (int dd = 0; dd < 8; ++dd) fence_regs(S[dd]);
    if (kt + 1 < K_tiles) {
      cp_async_wait<0>();
      __syncthreads();
    }
  }
}

__device__ __forceinline__ void store_pair_co(
    Tensor4DMutView out, int64_t out_pix, int co_base, int CO,
    u64 v0, u64 v1, bool pix_ok, bool vec_out) {
  if (!pix_ok) return;
  if (vec_out && (co_base + 1) < CO) {
    *reinterpret_cast<ulonglong2*>(out.ptr + out_pix + co_base) = make_ulonglong2(v0, v1);
    return;
  }
  if (co_base < CO)     out.ptr[out_pix + static_cast<int64_t>(co_base) * out.sC]     = static_cast<int64_t>(v0);
  if (co_base + 1 < CO) out.ptr[out_pix + static_cast<int64_t>(co_base + 1) * out.sC] = static_cast<int64_t>(v1);
}

__device__ __forceinline__ bool out_is_vec128_nhwc(const Tensor4DMutView& out) {
  return (out.sC == 1)
      && ((reinterpret_cast<uintptr_t>(out.ptr) & 15u) == 0u)
      && ((out.sN & 1) == 0) && ((out.sH & 1) == 0) && ((out.sW & 1) == 0);
}

template <class RNG, bool USE_TS>
__device__ __forceinline__ void epilogue_ss_pass1_3x3(
    const u32 (&S)[8][16],
    u32* __restrict__ sT1_lo, u32* __restrict__ sT1_hi,
    u32* __restrict__ sZ0_lo, u32* __restrict__ sZ0_hi,
    const MaskBlock<RNG>& mblk, u64 seed_s, u64 thread_key,
    Tensor4DMutView out, int b, int oh0_wg, int ow0, int co0,
    int OH, int OW, int CO, int wg_tid) {
  u64 p00[8], p01[8];
  #pragma unroll
  for (int q = 0; q < 8; ++q) {
    p00[q] = horner_u32_to_u64(
        S[0][q], S[1][q], S[2][q], S[3][q],
        S[4][q], S[5][q], S[6][q], S[7][q]);
    p01[q] = horner_u32_to_u64(
        S[0][q + 8], S[1][q + 8], S[2][q + 8], S[3][q + 8],
        S[4][q + 8], S[5][q + 8], S[6][q + 8], S[7][q + 8]);
  }

  const int warp = wg_tid >> 5;
  const int lane = wg_tid & 31;
  const int g    = lane >> 2;
  const int t    = lane & 3;
  const int co_even_stride = (CO + 1) & ~1;
  const bool vec_out = out_is_vec128_nhwc(out);

  constexpr bool THREAD_ST = !conv_is_hwfifo<RNG>::value;
  RNG st;
  if constexpr (THREAD_ST) mask_init(&st, mblk, seed_s, thread_key, 0);

  #pragma unroll
  for (int cv = 0; cv < 4; ++cv) {
    const int c  = cv >> 1;
    const int v1 = cv & 1;
    const int row = (warp << 4) + g + (v1 << 3);
    const int oh  = oh0_wg + (row >> 3);
    const int ow  = ow0 + (row & 7);
    const int col0 = (c << 3) + (t << 1);
    const int co_base = co0 + col0;
    const bool pix_ok = (oh < OH && ow < OW);

    const u64 e0 = (static_cast<u64>(b) * OH + (oh < OH ? oh : 0)) * OW
                 + (ow < OW ? ow : 0);
    const u64 key0 = e0 * static_cast<u64>(co_even_stride) + static_cast<u64>(co_base);
    const int64_t out_pix = static_cast<int64_t>(b) * out.sN
                          + static_cast<int64_t>(oh) * out.sH
                          + static_cast<int64_t>(ow) * out.sW;

    if constexpr (!THREAD_ST) mask_init(&st, mblk, seed_s, key0, 0);
    const int q0 = (cv << 1);
    const int q1 = q0 + 1;

    if constexpr (USE_TS) {
      const u64 s0 = random_u64(&st);
      const u64 z0_0 = opaque_add_u64(p00[q0], s0);
      const u64 t1_0 = opaque_sub_u64(p01[q0], s0);
      sZ0_lo[(q0 << 7) + wg_tid] = static_cast<u32>(z0_0);
      sZ0_hi[(q0 << 7) + wg_tid] = static_cast<u32>(z0_0 >> 32);
      sT1_lo[(q0 << 7) + wg_tid] = static_cast<u32>(t1_0);
      sT1_hi[(q0 << 7) + wg_tid] = static_cast<u32>(t1_0 >> 32);
      const u64 s1 = random_u64(&st);
      const u64 z0_1 = opaque_add_u64(p00[q1], s1);
      const u64 t1_1 = opaque_sub_u64(p01[q1], s1);
      sZ0_lo[(q1 << 7) + wg_tid] = static_cast<u32>(z0_1);
      sZ0_hi[(q1 << 7) + wg_tid] = static_cast<u32>(z0_1 >> 32);
      sT1_lo[(q1 << 7) + wg_tid] = static_cast<u32>(t1_1);
      sT1_hi[(q1 << 7) + wg_tid] = static_cast<u32>(t1_1 >> 32);
    } else {
      const u64 s0 = random_u64(&st);
      const u64 z0_0 = opaque_add_u64(p00[q0], s0);
      const u64 t1_0 = opaque_sub_u64(p01[q0], s0);
      sT1_lo[(q0 << 7) + wg_tid] = static_cast<u32>(t1_0);
      sT1_hi[(q0 << 7) + wg_tid] = static_cast<u32>(t1_0 >> 32);
      const u64 s1 = random_u64(&st);
      const u64 z0_1 = opaque_add_u64(p00[q1], s1);
      const u64 t1_1 = opaque_sub_u64(p01[q1], s1);
      sT1_lo[(q1 << 7) + wg_tid] = static_cast<u32>(t1_1);
      sT1_hi[(q1 << 7) + wg_tid] = static_cast<u32>(t1_1 >> 32);
      store_pair_co(out, out_pix, co_base, CO, z0_0, z0_1, pix_ok, vec_out);
    }
  }
}

template <class RNG, bool USE_TS, int NWG>
__device__ __forceinline__ void epilogue_ss_pass2_3x3(
    const u32 (&S)[8][16],
    const u32* __restrict__ sT1_lo, const u32* __restrict__ sT1_hi,
    const u32* __restrict__ sZ0_lo, const u32* __restrict__ sZ0_hi,
    unsigned int* __restrict__ s_ts,
    const MaskBlock<RNG>& mblk, u64 seed_ts, u64 chunk_id, u64 thread_key, int log2_div,
    Tensor4DMutView out, int b0, int n, int oh0_wg, int ow0, int co0,
    int OH, int OW, int CO, int wg, int wg_tid) {
  const int warp = wg_tid >> 5;
  const int lane = wg_tid & 31;
  const int g    = lane >> 2;
  const int t    = lane & 3;
  const bool vec_out = out_is_vec128_nhwc(out);

  if constexpr (!USE_TS) {
    const int b1 = n + b0;
    #pragma unroll
    for (int cv = 0; cv < 4; ++cv) {
      const int c   = cv >> 1;
      const int v1  = cv & 1;
      const int row = (warp << 4) + g + (v1 << 3);
      const int oh  = oh0_wg + (row >> 3);
      const int ow  = ow0 + (row & 7);
      const int co_base = co0 + (c << 3) + (t << 1);
      const int q0 = (cv << 1);
      const int q1 = q0 + 1;

      const u64 p10_0 = horner_u32_to_u64(
          S[0][q0], S[1][q0], S[2][q0], S[3][q0],
          S[4][q0], S[5][q0], S[6][q0], S[7][q0]);
      const u64 p11_0 = horner_u32_to_u64(
          S[0][q0 + 8], S[1][q0 + 8], S[2][q0 + 8], S[3][q0 + 8],
          S[4][q0 + 8], S[5][q0 + 8], S[6][q0 + 8], S[7][q0 + 8]);
      const u64 p10_1 = horner_u32_to_u64(
          S[0][q1], S[1][q1], S[2][q1], S[3][q1],
          S[4][q1], S[5][q1], S[6][q1], S[7][q1]);
      const u64 p11_1 = horner_u32_to_u64(
          S[0][q1 + 8], S[1][q1 + 8], S[2][q1 + 8], S[3][q1 + 8],
          S[4][q1 + 8], S[5][q1 + 8], S[6][q1 + 8], S[7][q1 + 8]);

      const u64 t1_0 = (static_cast<u64>(sT1_hi[(q0 << 7) + wg_tid]) << 32)
                     | static_cast<u64>(sT1_lo[(q0 << 7) + wg_tid]);
      const u64 t1_1 = (static_cast<u64>(sT1_hi[(q1 << 7) + wg_tid]) << 32)
                     | static_cast<u64>(sT1_lo[(q1 << 7) + wg_tid]);

      const u64 z1_0 = opaque_add_u64(pin_bar_u64(opaque_add_u64(t1_0, p10_0)), p11_0);
      const u64 z1_1 = opaque_add_u64(pin_bar_u64(opaque_add_u64(t1_1, p10_1)), p11_1);
      const int64_t out_pix = static_cast<int64_t>(b1) * out.sN
                            + static_cast<int64_t>(oh) * out.sH
                            + static_cast<int64_t>(ow) * out.sW;
      store_pair_co(out, out_pix, co_base, CO, z1_0, z1_1, (oh < OH && ow < OW), vec_out);
    }
  } else {
    u64 z1[8];
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
      const u64 p10 = horner_u32_to_u64(
          S[0][q], S[1][q], S[2][q], S[3][q],
          S[4][q], S[5][q], S[6][q], S[7][q]);
      const u64 p11 = horner_u32_to_u64(
          S[0][q + 8], S[1][q + 8], S[2][q + 8], S[3][q + 8],
          S[4][q + 8], S[5][q + 8], S[6][q + 8], S[7][q + 8]);
      const u64 t1_q = (static_cast<u64>(sT1_hi[(q << 7) + wg_tid]) << 32)
                     | static_cast<u64>(sT1_lo[(q << 7) + wg_tid]);
      z1[q] = opaque_add_u64(pin_bar_u64(opaque_add_u64(t1_q, p10)), p11);
    }

    if constexpr (!conv_is_hwfifo<RNG>::value && mask_block_words<RNG>::value == 16) {
      __syncthreads();
      mask_cta_fill<RNG, 1, NWG * 1024>(s_ts, mblk, seed_ts, chunk_id, NWG * 1024);
    }
    RNG stt;
    if constexpr (!conv_is_hwfifo<RNG>::value && mask_block_words<RNG>::value != 16)
      mask_init(&stt, mblk, seed_ts, thread_key, 0);

    const int flat_tid = (wg << 7) + wg_tid;
    #pragma unroll
    for (int cv = 0; cv < 4; ++cv) {
      const int c   = cv >> 1;
      const int v1  = cv & 1;
      const int row = (warp << 4) + g + (v1 << 3);
      const int oh  = oh0_wg + (row >> 3);
      const int ow  = ow0 + (row & 7);
      const int co_base = co0 + (c << 3) + (t << 1);
      const bool pix_ok = (oh < OH && ow < OW);
      const int q0 = cv << 1;
      const int q1 = q0 + 1;

      const u64 z0_0 = (static_cast<u64>(sZ0_hi[(q0 << 7) + wg_tid]) << 32)
                     | static_cast<u64>(sZ0_lo[(q0 << 7) + wg_tid]);
      const u64 z0_1 = (static_cast<u64>(sZ0_hi[(q1 << 7) + wg_tid]) << 32)
                     | static_cast<u64>(sZ0_lo[(q1 << 7) + wg_tid]);

      u64 o0_0, o1_0, o0_1, o1_1;
      if constexpr (conv_is_hwfifo<RNG>::value) {
        const u64 e0 = (static_cast<u64>(b0) * OH + (oh < OH ? oh : 0)) * OW
                     + (ow < OW ? ow : 0);
        const u64 key0 = e0 * static_cast<u64>(CO) + static_cast<u64>(co_base);
        conv_ts1_pair<RNG>(mblk, seed_ts, key0,     z0_0, z1[q0], log2_div, &o0_0, &o1_0);
        conv_ts1_pair<RNG>(mblk, seed_ts, key0 + 1, z0_1, z1[q1], log2_div, &o0_1, &o1_1);
      } else if constexpr (mask_block_words<RNG>::value == 16) {
        ts::ts1_biased(s_ts[flat_tid * 8 + q0], z0_0, z1[q0], log2_div, &o0_0, &o1_0);
        ts::ts1_biased(s_ts[flat_tid * 8 + q1], z0_1, z1[q1], log2_div, &o0_1, &o1_1);
      } else {
        ts::ts1_biased_st(&stt, z0_0, z1[q0], log2_div, &o0_0, &o1_0);
        ts::ts1_biased_st(&stt, z0_1, z1[q1], log2_div, &o0_1, &o1_1);
      }
      const int64_t out0_pix = static_cast<int64_t>(b0) * out.sN
                             + static_cast<int64_t>(oh) * out.sH
                             + static_cast<int64_t>(ow) * out.sW;
      const int64_t out1_pix = out0_pix + static_cast<int64_t>(n) * out.sN;
      store_pair_co(out, out0_pix, co_base, CO, o0_0, o0_1, pix_ok, vec_out);
      store_pair_co(out, out1_pix, co_base, CO, o1_0, o1_1, pix_ok, vec_out);
    }
  }
}

template <class RNG, int CI_SPEC, bool USE_TS = false, int NWG = 1, bool TS1 = false>
__global__ void __launch_bounds__(NWG * 128)
conv3x3_ss_tc_wgmma_kernel(
    Tensor4DView x, const u8* __restrict__ w_packed, Tensor4DMutView out,
    Conv2DDesc d, u64 seed_s, const int64_t* __restrict__ sd, int64_t sbase,
    int log2_div, u64 seed_ts) {
  constexpr int NTHREADS = NWG * 128;
  constexpr int PATCH_H  = 10;
  constexpr int PIX      = PATCH_H * 10;

  MaskBlock<RNG> mblk;
  if (sd) {
    seed_s = static_cast<u64>(sd[sbase + 1]);
    seed_ts = static_cast<u64>(sd[sbase + 2]);
  }

  extern __shared__ u8 dyn_smem[];
  u8* base = align256_smem(dyn_smem + mask_smem<RNG>::words * sizeof(unsigned int));

  const int tid     = threadIdx.x;
  const int wg      = 0;
  const int wg_tid  = tid;
  const int co_t    = blockIdx.x;
  const int tile_hw = blockIdx.y;
  const int b       = blockIdx.z;
  const u64 chunk_id = (static_cast<u64>(b) * gridDim.y + tile_hw) * gridDim.x + co_t;
  const u64 thread_key = chunk_id * static_cast<u64>(NTHREADS) + static_cast<u64>(tid);

  const int tw     = (d.OW + 7) >> 3;
  const int oh0    = (tile_hw / tw) << 3;
  const int oh0_wg = oh0 + (wg << 3);
  const int ow0    = (tile_hw % tw) << 3;
  const int co0    = co_t << 4;

  constexpr int K_TILES = (CI_SPEC * 9 + 31) / 32;
  const u8* w_co_base = w_packed + static_cast<size_t>(co_t) * K_TILES * 8192;

  if constexpr (CI_SPEC == 3) {
    cp_async_tile<8192, NTHREADS>(base, w_co_base, tid);
    cp_async_commit();

    constexpr int SA_BYTES = NWG * 16384;
    constexpr int SX_PAD   = 2560;
    constexpr int T1_OFF   = 8192 + SA_BYTES + SX_PAD;
    constexpr int Z0_OFF   = T1_OFF + NWG * 8192;
    u32* sT1_lo = reinterpret_cast<u32*>(base + T1_OFF + wg * 8192);
    u32* sT1_hi = reinterpret_cast<u32*>(base + T1_OFF + wg * 8192 + 4096);
    u32* sZ0_lo = reinterpret_cast<u32*>(base + Z0_OFF + wg * 8192);
    u32* sZ0_hi = reinterpret_cast<u32*>(base + Z0_OFF + wg * 8192 + 4096);
    unsigned int* s_ts = reinterpret_cast<unsigned int*>(base + 8192);

    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
      u8*  sA_all = base + 8192;
      u64* sX     = reinterpret_cast<u64*>(base + 8192 + SA_BYTES);
      stage_patch10x10_ci3_to_sA(sA_all, sX, x, pass == 0 ? b : (d.n + b), oh0, ow0, d.H, d.W, tid);
      if (pass == 0) cp_async_wait<0>();
      __syncthreads();

      u32 S[8][16];
      #pragma unroll
      for (int dd = 0; dd < 8; ++dd) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) S[dd][r] = 0u;
      }
      const uint64_t desc_b = make_desc_sw32(base);
      const u8* sA_wg = sA_all + wg * 16384;
      u32 rA[2][4];
      #pragma unroll
      for (int dd = 0; dd < 8; ++dd) fence_regs(S[dd]);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int buf = i & 1;
        if (i >= 2) wg_wait<1>();
        load_rA_sw32_ldsm(rA[buf], sA_wg + i * 2048, wg_tid);
        fence_rA(rA[buf]);
        wg_arrive();
        #pragma unroll
        for (int j = 0; j < 8 - i; ++j) {
          wgmma_64x32x32_u8u8_rs(
              S[i + j], rA[buf], desc_b + static_cast<uint64_t>(j * 64),
              (i == 0) ? ScaleOut::Zero : ScaleOut::One);
        }
        wg_commit();
      }
      wg_wait<0>();
      #pragma unroll
      for (int dd = 0; dd < 8; ++dd) fence_regs(S[dd]);

      if (pass == 0) {
        epilogue_ss_pass1_3x3<RNG, USE_TS>(
            S, sT1_lo, sT1_hi, sZ0_lo, sZ0_hi, mblk, seed_s, thread_key,
            out, b, oh0_wg, ow0, co0, d.OH, d.OW, d.CO, wg_tid);
        __syncthreads();
      } else {
        epilogue_ss_pass2_3x3<RNG, USE_TS, NWG>(
            S, sT1_lo, sT1_hi, sZ0_lo, sZ0_hi, s_ts, mblk, seed_ts, chunk_id, thread_key, log2_div,
            out, b, d.n, oh0_wg, ow0, co0, d.OH, d.OW, d.CO, wg, wg_tid);
      }
    }
  } else {
    u8*  sB0 = base;
    u8*  sB1 = base + 8192;
    u32* sX8 = reinterpret_cast<u32*>(base + 16384);
    constexpr int SX8_BYTES = (CI_SPEC == 16) ? (PIX * 128) : (PIX * 256);
    constexpr int T1_OFF    = 16384 + SX8_BYTES;
    constexpr int Z0_OFF    = T1_OFF + NWG * 8192;
    u32* sT1_lo = reinterpret_cast<u32*>(base + T1_OFF + wg * 8192);
    u32* sT1_hi = reinterpret_cast<u32*>(base + T1_OFF + wg * 8192 + 4096);
    u32* sZ0_lo = reinterpret_cast<u32*>(base + Z0_OFF + wg * 8192);
    u32* sZ0_hi = reinterpret_cast<u32*>(base + Z0_OFF + wg * 8192 + 4096);
    unsigned int* s_ts = reinterpret_cast<unsigned int*>(base);

    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
      u32 S[8][16];
      #pragma unroll
      for (int dd = 0; dd < 8; ++dd) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) S[dd][r] = 0u;
      }

      if constexpr (CI_SPEC == 64) {
        const uint64_t desc_b_base0 = make_desc_sw32(sB0);
        const uint64_t desc_b_base1 = make_desc_sw32(sB1);
        #pragma unroll 1
        for (int ch_half = 0; ch_half < 2; ++ch_half) {
          if (ch_half > 0) __syncthreads();
          cp_async_tile<8192, NTHREADS>(sB0, w_co_base + static_cast<size_t>(ch_half) * 8192, tid);
          cp_async_commit();
          stage_patch_ci64_half_to_sX8<NTHREADS>(
              sX8, x, pass == 0 ? b : (d.n + b), oh0, ow0, d.H, d.W, ch_half, tid);
          cp_async_wait<0>();
          __syncthreads();

          #pragma unroll 1
          for (int tap = 0; tap < 9; ++tap) {
            const int cur = tap & 1;
            const uint64_t desc_b_cur = (cur == 0) ? desc_b_base0 : desc_b_base1;
            u8* sB_nxt = (cur == 0) ? sB1 : sB0;
            if (tap + 1 < 9) {
              const int kt_nxt = ((tap + 1) << 1) + ch_half;
              cp_async_tile<8192, NTHREADS>(sB_nxt, w_co_base + static_cast<size_t>(kt_nxt) * 8192, tid);
              cp_async_commit();
            }
            u32 rA[2][4];
            #pragma unroll
            for (int dd = 0; dd < 8; ++dd) fence_regs(S[dd]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
              const int buf = i & 1;
              if (i >= 2) wg_wait<1>();
              load_rA_from_sX8_patch<32>(rA[buf], sX8, tap, i, wg_tid, wg << 3);
              fence_rA(rA[buf]);
              wg_arrive();
              #pragma unroll
              for (int j = 0; j < 8 - i; ++j) {
                wgmma_64x32x32_u8u8_rs(S[i + j], rA[buf], desc_b_cur + static_cast<uint64_t>(j * 64), ScaleOut::One);
              }
              wg_commit();
            }
            wg_wait<0>();
            #pragma unroll
            for (int dd = 0; dd < 8; ++dd) fence_regs(S[dd]);
            if (tap + 1 < 9) {
              cp_async_wait<0>();
              __syncthreads();
            }
          }
        }
      } else {
        cp_async_tile<8192, NTHREADS>(sB0, w_co_base, tid);
        cp_async_commit();
        stage_patch_to_sX8<CI_SPEC, NTHREADS>(
            sX8, x, pass == 0 ? b : (d.n + b), oh0, ow0, d.H, d.W, tid);
        cp_async_wait<0>();
        __syncthreads();
        run_kloop_3x3_sX8_ss_n32_preloaded<CI_SPEC, NTHREADS>(
            S, sX8, sB0, sB1, w_co_base, K_TILES, tid, wg_tid, wg << 3);
      }

      if (pass == 0) {
        epilogue_ss_pass1_3x3<RNG, USE_TS>(
            S, sT1_lo, sT1_hi, sZ0_lo, sZ0_hi, mblk, seed_s, thread_key,
            out, b, oh0_wg, ow0, co0, d.OH, d.OW, d.CO, wg_tid);
        __syncthreads();
      } else {
        epilogue_ss_pass2_3x3<RNG, USE_TS, NWG>(
            S, sT1_lo, sT1_hi, sZ0_lo, sZ0_hi, s_ts, mblk, seed_ts, chunk_id, thread_key, log2_div,
            out, b, d.n, oh0_wg, ow0, co0, d.OH, d.OW, d.CO, wg, wg_tid);
      }
    }
  }
}

struct Im2ColRowInfo {
  int64_t b_off;
  int ih_base;   // oh * sh - ph
  int iw_base;   // ow * sw - pw
  bool ok;
};

__device__ __forceinline__ Im2ColRowInfo make_im2col_row(
    int mg, int M_tot, int HW_out, const Conv2DDesc& d, int64_t sN) {
  Im2ColRowInfo info;
  if (mg < M_tot) {
    const int b  = mg / HW_out;
    const int hw = mg - b * HW_out;
    const int oh = hw / d.OW;
    const int ow = hw - oh * d.OW;
    info.b_off   = static_cast<int64_t>(b) * sN;
    info.ih_base = oh * d.sh - d.ph;
    info.iw_base = ow * d.sw - d.pw;
    info.ok      = true;
  } else {
    info.b_off   = 0;
    info.ih_base = 0;
    info.iw_base = 0;
    info.ok      = false;
  }
  return info;
}

__device__ __forceinline__ void conv_load_im2col_4u64_row_fast(
    u64 (&v)[4], Tensor4DView x, const Conv2DDesc& d,
    const Im2ColRowInfo& r, int64_t share_off_sN,
    int k_base, int K, bool ci_mul4, int fh4, int fw4, int64_t ci_off4, bool vec128) {
  v[0] = 0ULL; v[1] = 0ULL; v[2] = 0ULL; v[3] = 0ULL;
  if (!r.ok || k_base >= K) return;
  if (ci_mul4) {
    const int ih = r.ih_base + fh4;
    const int iw = r.iw_base + fw4;
    if (ih >= 0 && ih < d.H && iw >= 0 && iw < d.W) {
      const int64_t p = r.b_off + share_off_sN
                      + static_cast<int64_t>(ih) * x.sH
                      + static_cast<int64_t>(iw) * x.sW + ci_off4;
      if (vec128) {
        const ulonglong2 q0 = *reinterpret_cast<const ulonglong2*>(x.ptr + p);
        const ulonglong2 q1 = *reinterpret_cast<const ulonglong2*>(x.ptr + p + 2);
        v[0] = q0.x; v[1] = q0.y; v[2] = q1.x; v[3] = q1.y;
      } else {
        v[0] = static_cast<u64>(x.ptr[p]);
        v[1] = static_cast<u64>(x.ptr[p + x.sC]);
        v[2] = static_cast<u64>(x.ptr[p + 2 * x.sC]);
        v[3] = static_cast<u64>(x.ptr[p + 3 * x.sC]);
      }
    }
  } else {
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int kk = k_base + u;
      if (kk < K) {
        const int tap = kk / d.CI;
        const int ci  = kk - tap * d.CI;
        const int fh  = tap / d.FW;
        const int fw  = tap - fh * d.FW;
        const int ih  = r.ih_base + fh;
        const int iw  = r.iw_base + fw;
        if (ih >= 0 && ih < d.H && iw >= 0 && iw < d.W) {
          v[u] = static_cast<u64>(x.ptr[
              r.b_off + share_off_sN
            + static_cast<int64_t>(ih) * x.sH
            + static_cast<int64_t>(iw) * x.sW
            + static_cast<int64_t>(ci) * x.sC]);
        }
      }
    }
  }
}

__device__ __forceinline__ void load_im2col_rA_direct_rs(
    u32 (&rA_lo)[4][4], u32 (&rA_hi)[4][4],
    Tensor4DView x, const Conv2DDesc& d,
    const Im2ColRowInfo& r0, const Im2ColRowInfo& r1,
    int64_t share_off_sN, int kt, int t4, bool vec128) {
  const int K = d.CI * d.FH * d.FW;
  const bool ci_mul4 = ((d.CI & 3) == 0);
  const int k_base0 = (kt << 5) + (t4 << 2);
  const int k_base1 = k_base0 + 16;

  int fh0 = 0, fw0 = 0;
  int64_t ci_off0 = 0;
  if (ci_mul4 && k_base0 < K) {
    const int tap = k_base0 / d.CI;
    const int ci0 = k_base0 - tap * d.CI;
    fh0 = tap / d.FW;
    fw0 = tap - fh0 * d.FW;
    ci_off0 = static_cast<int64_t>(ci0) * x.sC;
  }
  u64 v[4];
  conv_load_im2col_4u64_row_fast(v, x, d, r0, share_off_sN, k_base0, K, ci_mul4, fh0, fw0, ci_off0, vec128);
  transpose_4x4_bytes((u32)v[0], (u32)v[1], (u32)v[2], (u32)v[3],
                      rA_lo[0][0], rA_lo[1][0], rA_lo[2][0], rA_lo[3][0]);
  transpose_4x4_bytes((u32)(v[0] >> 32), (u32)(v[1] >> 32), (u32)(v[2] >> 32), (u32)(v[3] >> 32),
                      rA_hi[0][0], rA_hi[1][0], rA_hi[2][0], rA_hi[3][0]);
  conv_load_im2col_4u64_row_fast(v, x, d, r1, share_off_sN, k_base0, K, ci_mul4, fh0, fw0, ci_off0, vec128);
  transpose_4x4_bytes((u32)v[0], (u32)v[1], (u32)v[2], (u32)v[3],
                      rA_lo[0][1], rA_lo[1][1], rA_lo[2][1], rA_lo[3][1]);
  transpose_4x4_bytes((u32)(v[0] >> 32), (u32)(v[1] >> 32), (u32)(v[2] >> 32), (u32)(v[3] >> 32),
                      rA_hi[0][1], rA_hi[1][1], rA_hi[2][1], rA_hi[3][1]);

  int fh1 = 0, fw1 = 0;
  int64_t ci_off1 = 0;
  if (ci_mul4 && k_base1 < K) {
    const int tap = k_base1 / d.CI;
    const int ci0 = k_base1 - tap * d.CI;
    fh1 = tap / d.FW;
    fw1 = tap - fh1 * d.FW;
    ci_off1 = static_cast<int64_t>(ci0) * x.sC;
  }
  conv_load_im2col_4u64_row_fast(v, x, d, r0, share_off_sN, k_base1, K, ci_mul4, fh1, fw1, ci_off1, vec128);
  transpose_4x4_bytes((u32)v[0], (u32)v[1], (u32)v[2], (u32)v[3],
                      rA_lo[0][2], rA_lo[1][2], rA_lo[2][2], rA_lo[3][2]);
  transpose_4x4_bytes((u32)(v[0] >> 32), (u32)(v[1] >> 32), (u32)(v[2] >> 32), (u32)(v[3] >> 32),
                      rA_hi[0][2], rA_hi[1][2], rA_hi[2][2], rA_hi[3][2]);
  conv_load_im2col_4u64_row_fast(v, x, d, r1, share_off_sN, k_base1, K, ci_mul4, fh1, fw1, ci_off1, vec128);
  transpose_4x4_bytes((u32)v[0], (u32)v[1], (u32)v[2], (u32)v[3],
                      rA_lo[0][3], rA_lo[1][3], rA_lo[2][3], rA_lo[3][3]);
  transpose_4x4_bytes((u32)(v[0] >> 32), (u32)(v[1] >> 32), (u32)(v[2] >> 32), (u32)(v[3] >> 32),
                      rA_hi[0][3], rA_hi[1][3], rA_hi[2][3], rA_hi[3][3]);
}

template <int NTHREADS>
__device__ __forceinline__ void run_kloop_im2col_ss_rs_n32(
    u32 (&S)[8][16], u8* __restrict__ sB0, u8* __restrict__ sB1,
    Tensor4DView x, const u8* __restrict__ w_co_base,
    const Conv2DDesc& d, const Im2ColRowInfo& r0, const Im2ColRowInfo& r1,
    int64_t share_off_sN, int K_tiles, bool sb0_already_ready, bool sb0_already_issued,
    int tid, int t4, bool vec128) {
  #pragma unroll
  for (int d_i = 0; d_i < 8; ++d_i) {
    #pragma unroll
    for (int r = 0; r < 16; ++r) S[d_i][r] = 0u;
  }

  if (!sb0_already_ready && !sb0_already_issued) {
    cp_async_tile<8192, NTHREADS>(sB0, w_co_base, tid);
    cp_async_commit();
  }

  const uint64_t desc_b_base0 = make_desc_sw32(sB0);
  const uint64_t desc_b_base1 = make_desc_sw32(sB1);

  #pragma unroll 1
  for (int kt = 0; kt < K_tiles; ++kt) {
    const int cur = kt & 1;
    const uint64_t desc_b_cur = (cur == 0) ? desc_b_base0 : desc_b_base1;
    u8* sB_nxt = (cur == 0) ? sB1 : sB0;

    u32 rA_lo[4][4], rA_hi[4][4];
    load_im2col_rA_direct_rs(rA_lo, rA_hi, x, d, r0, r1, share_off_sN, kt, t4, vec128);

    if (!sb0_already_ready) {
      cp_async_wait<0>();
      __syncthreads();
    }

    if (kt + 1 < K_tiles) {
      cp_async_tile<8192, NTHREADS>(sB_nxt, w_co_base + static_cast<size_t>(kt + 1) * 8192, tid);
      cp_async_commit();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) { fence_rA(rA_lo[i]); fence_rA(rA_hi[i]); }
    #pragma unroll
    for (int dd = 0; dd < 8; ++dd) fence_regs(S[dd]);
    wg_arrive();
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      #pragma unroll
      for (int j = 0; j < 8 - i; ++j) {
        wgmma_64x32x32_u8u8_rs(S[i + j], rA_lo[i], desc_b_cur + static_cast<uint64_t>(j * 64), ScaleOut::One);
      }
    }
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
      const int i = 4 + h;
      #pragma unroll
      for (int j = 0; j < 8 - i; ++j) {
        wgmma_64x32x32_u8u8_rs(S[i + j], rA_hi[h], desc_b_cur + static_cast<uint64_t>(j * 64), ScaleOut::One);
      }
    }
    wg_commit();
    wg_wait<0>();
    #pragma unroll
    for (int dd = 0; dd < 8; ++dd) fence_regs(S[dd]);
  }
}

template <class RNG, bool USE_TS, int NWG, bool TS1>
__global__ void __launch_bounds__(NWG * 128)
conv_im2col_ss_tc_wgmma_kernel(
    Tensor4DView x, const u8* __restrict__ w_packed, Tensor4DMutView out,
    Conv2DDesc d, u64 seed_s, const int64_t* __restrict__ sd, int64_t sbase,
    int log2_div, u64 seed_ts) {
  constexpr int NTHREADS = NWG * 128;

  MaskBlock<RNG> mblk;
  if (sd) {
    seed_s = static_cast<u64>(sd[sbase + 1]);
    seed_ts = static_cast<u64>(sd[sbase + 2]);
  }

  extern __shared__ u8 dyn_smem[];
  u8* base = align256_smem(dyn_smem + mask_smem<RNG>::words * sizeof(unsigned int));
  const int tid    = threadIdx.x;
  const int wg     = 0;
  const int wg_tid = tid;

  u8*  sB0    = base;
  u8*  sB1    = base + 8192;
  u32* sT1_lo = reinterpret_cast<u32*>(base + 16384 + wg * 8192);
  u32* sT1_hi = reinterpret_cast<u32*>(base + 16384 + wg * 8192 + 4096);
  constexpr int Z0_OFF = 16384 + NWG * 8192;
  u32* sZ0_lo = reinterpret_cast<u32*>(base + Z0_OFF + wg * 8192);
  u32* sZ0_hi = reinterpret_cast<u32*>(base + Z0_OFF + wg * 8192 + 4096);
  unsigned int* s_ts = reinterpret_cast<unsigned int*>(base);

  const int co_t   = blockIdx.x;
  const int m_tile = blockIdx.y;
  const int m0_wg  = (m_tile << 6) + (wg << 6);
  const int co0    = co_t << 4;
  const u64 chunk_id = static_cast<u64>(m_tile) * gridDim.x + co_t;
  const u64 thread_key = chunk_id * static_cast<u64>(NTHREADS) + static_cast<u64>(tid);
  const int K_tiles = (d.CI * d.FH * d.FW + 31) >> 5;
  const u8* w_co_base = w_packed + static_cast<size_t>(co_t) * K_tiles * 8192;

  const int warp = wg_tid >> 5;
  const int lane = wg_tid & 31;
  const int g    = lane >> 2;
  const int t4   = lane & 3;
  const int HW_out = d.OH * d.OW;
  const int M_tot  = d.n * HW_out;
  const bool vec128 = in_is_vec128_nhwc(x);

  const Im2ColRowInfo r0 = make_im2col_row(m0_wg + (warp << 4) + g,     M_tot, HW_out, d, x.sN);
  const Im2ColRowInfo r1 = make_im2col_row(m0_wg + (warp << 4) + g + 8, M_tot, HW_out, d, x.sN);

  if (K_tiles == 1) {
    cp_async_tile<8192, NTHREADS>(sB0, w_co_base, tid);
    cp_async_commit();
  }

  #pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    u32 S[8][16];
    const int64_t share_off_sN = (pass == 0) ? 0LL : (static_cast<int64_t>(d.n) * x.sN);
    const bool sb0_ready  = (K_tiles == 1 && pass == 1);
    const bool sb0_issued = (K_tiles == 1 && pass == 0);
    run_kloop_im2col_ss_rs_n32<NTHREADS>(
        S, sB0, sB1, x, w_co_base, d, r0, r1, share_off_sN, K_tiles,
        sb0_ready, sb0_issued, tid, t4, vec128);

    u64 pA[8], pB[8];
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
      pA[q] = horner_u32_to_u64(
          S[0][q], S[1][q], S[2][q], S[3][q],
          S[4][q], S[5][q], S[6][q], S[7][q]);
      pB[q] = horner_u32_to_u64(
          S[0][q + 8], S[1][q + 8], S[2][q + 8], S[3][q + 8],
          S[4][q + 8], S[5][q + 8], S[6][q + 8], S[7][q + 8]);
    }

    const bool vec_out = out_is_vec128_nhwc(out);
    if (pass == 0) {
      const int co_even_stride = (d.CO + 1) & ~1;
      constexpr bool THREAD_ST = !conv_is_hwfifo<RNG>::value;
      RNG st;
      if constexpr (THREAD_ST) mask_init(&st, mblk, seed_s, thread_key, 0);

      #pragma unroll
      for (int cv = 0; cv < 4; ++cv) {
        const int c  = cv >> 1;
        const int v1 = cv & 1;
        const int mg = m0_wg + (warp << 4) + g + (v1 << 3);
        const int col0 = (c << 3) + (t4 << 1);
        const int co_base = co0 + col0;
        const bool m_ok = (mg < M_tot);

        const u64 key0 = static_cast<u64>(m_ok ? mg : 0) * static_cast<u64>(co_even_stride)
                       + static_cast<u64>(co_base);
        if constexpr (!THREAD_ST) mask_init(&st, mblk, seed_s, key0, 0);
        const int q0 = (cv << 1);
        const int q1 = q0 + 1;

        const u64 s0 = random_u64(&st);
        const u64 z0_0 = opaque_add_u64(pA[q0], s0);
        const u64 t1_0 = opaque_sub_u64(pB[q0], s0);
        sZ0_lo[(q0 << 7) + wg_tid] = static_cast<u32>(z0_0);
        sZ0_hi[(q0 << 7) + wg_tid] = static_cast<u32>(z0_0 >> 32);
        sT1_lo[(q0 << 7) + wg_tid] = static_cast<u32>(t1_0);
        sT1_hi[(q0 << 7) + wg_tid] = static_cast<u32>(t1_0 >> 32);
        const u64 s1 = random_u64(&st);
        const u64 z0_1 = opaque_add_u64(pA[q1], s1);
        const u64 t1_1 = opaque_sub_u64(pB[q1], s1);
        sZ0_lo[(q1 << 7) + wg_tid] = static_cast<u32>(z0_1);
        sZ0_hi[(q1 << 7) + wg_tid] = static_cast<u32>(z0_1 >> 32);
        sT1_lo[(q1 << 7) + wg_tid] = static_cast<u32>(t1_1);
        sT1_hi[(q1 << 7) + wg_tid] = static_cast<u32>(t1_1 >> 32);
      }
      __syncthreads();
    } else {
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const u64 t1_q = (static_cast<u64>(sT1_hi[(q << 7) + wg_tid]) << 32)
                       | static_cast<u64>(sT1_lo[(q << 7) + wg_tid]);
        pA[q] = opaque_add_u64(pin_bar_u64(opaque_add_u64(t1_q, pA[q])), pB[q]);
      }
      if constexpr (!conv_is_hwfifo<RNG>::value && mask_block_words<RNG>::value == 16) {
        __syncthreads();
        mask_cta_fill<RNG, 1, NWG * 1024>(s_ts, mblk, seed_ts, chunk_id, NWG * 1024);
      }
      RNG stt;
      if constexpr (!conv_is_hwfifo<RNG>::value && mask_block_words<RNG>::value != 16)
        mask_init(&stt, mblk, seed_ts, thread_key, 0);
      const int flat_tid = (wg << 7) + wg_tid;
      #pragma unroll
      for (int cv = 0; cv < 4; ++cv) {
        const int c  = cv >> 1;
        const int v1 = cv & 1;
        const int mg = m0_wg + (warp << 4) + g + (v1 << 3);
        const int co_base = co0 + (c << 3) + (t4 << 1);
        const int q0 = (cv << 1);
        const int q1 = q0 + 1;
        const u64 z0_0 = (static_cast<u64>(sZ0_hi[(q0 << 7) + wg_tid]) << 32)
                       | static_cast<u64>(sZ0_lo[(q0 << 7) + wg_tid]);
        const u64 z0_1 = (static_cast<u64>(sZ0_hi[(q1 << 7) + wg_tid]) << 32)
                       | static_cast<u64>(sZ0_lo[(q1 << 7) + wg_tid]);
        u64 o0_0, o1_0, o0_1, o1_1;
        if constexpr (conv_is_hwfifo<RNG>::value) {
          const u64 key0 = static_cast<u64>(mg < M_tot ? mg : 0) * static_cast<u64>(d.CO)
                         + static_cast<u64>(co_base);
          conv_ts1_pair<RNG>(mblk, seed_ts, key0,     z0_0, pA[q0], log2_div, &o0_0, &o1_0);
          conv_ts1_pair<RNG>(mblk, seed_ts, key0 + 1, z0_1, pA[q1], log2_div, &o0_1, &o1_1);
        } else if constexpr (mask_block_words<RNG>::value == 16) {
          ts::ts1_biased(s_ts[flat_tid * 8 + q0], z0_0, pA[q0], log2_div, &o0_0, &o1_0);
          ts::ts1_biased(s_ts[flat_tid * 8 + q1], z0_1, pA[q1], log2_div, &o0_1, &o1_1);
        } else {
          ts::ts1_biased_st(&stt, z0_0, pA[q0], log2_div, &o0_0, &o1_0);
          ts::ts1_biased_st(&stt, z0_1, pA[q1], log2_div, &o0_1, &o1_1);
        }
        if (mg < M_tot) {
          const int b  = mg / HW_out;
          const int hw = mg - b * HW_out;
          const int oh = hw / d.OW;
          const int ow = hw - oh * d.OW;
          const int64_t out0_pix = static_cast<int64_t>(b) * out.sN
                                 + static_cast<int64_t>(oh) * out.sH
                                 + static_cast<int64_t>(ow) * out.sW;
          const int64_t out1_pix = out0_pix + static_cast<int64_t>(d.n) * out.sN;
          store_pair_co(out, out0_pix, co_base, d.CO, o0_0, o0_1, true, vec_out);
          store_pair_co(out, out1_pix, co_base, d.CO, o1_0, o1_1, true, vec_out);
        }
      }
    }
  }
}

// Public weights

template <int LVLS, int LAYOUT_ID>
__global__ void conv_prep_w_pub_s8_kernel(
    Filter4DView w, int CO, int CI, int FH, int FW,
    s8* __restrict__ w_packed) {
  constexpr int CO_TILE = 16;
  const int K = CI * FH * FW;
  const int K_tiles = (K + 31) >> 5;
  const int CO_tiles = (CO + CO_TILE - 1) / CO_TILE;
  const int total = (CO_tiles * CO_TILE) * (K_tiles * 32);

  const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int k_pad  = idx % (K_tiles * 32);
  const int co_idx = idx / (K_tiles * 32);
  const int co_t   = co_idx / CO_TILE;
  const int co_loc = co_idx - co_t * CO_TILE;
  const int kt     = k_pad >> 5;
  const int k_loc  = k_pad & 31;

  s8 bl[LVLS];
  if (co_idx < CO && k_pad < K) {
    const int tap = k_pad / CI;
    const int ci  = k_pad - tap * CI;
    const int fh  = tap / FW;
    const int fw  = tap - fh * FW;
    const int64_t val = w.ptr[
        static_cast<int64_t>(co_idx) * w.sCO
      + static_cast<int64_t>(ci) * w.sCI
      + static_cast<int64_t>(fh) * w.sFH
      + static_cast<int64_t>(fw) * w.sFW];
    decompose_balanced_s8<LVLS>(val, bl);
  } else {
    #pragma unroll
    for (int l = 0; l < LVLS; ++l) bl[l] = 0;
  }

  const size_t tile_bytes = static_cast<size_t>(CO_TILE) * LVLS * 32;
  s8* tile_base = w_packed + (static_cast<size_t>(co_t) * K_tiles + kt) * tile_bytes;

  #pragma unroll
  for (int l = 0; l < LVLS; ++l) {
    tile_base[swiz32_byte_off(l * 16 + co_loc, k_loc)] = bl[l];
  }
}

template <bool PERM8>
__device__ __forceinline__ void stage_im2col_slice_pub_to_sA(
    u8* __restrict__ sA, Tensor4DView x, const Conv2DDesc& d,
    int m0, int kt, int tid) {
  const int K = d.CI * d.FH * d.FW;
  const int HW_out = d.OH * d.OW;
  const int pix_tot = PERM8 ? (d.n * HW_out) : (2 * d.n * HW_out);
  const int k4     = tid & 7;
  const int k_base = (kt << 5) + (k4 << 2);
  const int m_tid  = tid >> 3;
  const bool vec128 = in_is_vec128_nhwc(x);

  if ((d.CI & 3) == 0 && k_base < K) {
    const int tap = k_base / d.CI;
    const int ci0 = k_base - tap * d.CI;
    const int fh  = tap / d.FW;
    const int fw  = tap - fh * d.FW;
    const int64_t ci_off = static_cast<int64_t>(ci0) * x.sC;

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int m = m_tid + (it << 4);
      int b_full, oh, ow;
      bool m_ok;
      if constexpr (PERM8) {
        const int pix_loc = ((m >> 4) << 3) | (m & 7);
        const int sh_id   = (m >> 3) & 1;
        const int pg      = m0 + pix_loc;
        m_ok = (pg < pix_tot);
        const int bh = m_ok ? (pg / HW_out) : 0;
        const int hw = m_ok ? (pg - bh * HW_out) : 0;
        b_full = bh + sh_id * d.n;
        oh = hw / d.OW;
        ow = hw - oh * d.OW;
      } else {
        const int mg = m0 + m;
        m_ok = (mg < pix_tot);
        b_full = m_ok ? (mg / HW_out) : 0;
        const int hw = m_ok ? (mg - b_full * HW_out) : 0;
        oh = hw / d.OW;
        ow = hw - oh * d.OW;
      }

      u64 v0 = 0ULL, v1 = 0ULL, v2 = 0ULL, v3 = 0ULL;
      if (m_ok) {
        const int ih = oh * d.sh - d.ph + fh;
        const int iw = ow * d.sw - d.pw + fw;
        if (ih >= 0 && ih < d.H && iw >= 0 && iw < d.W) {
          const int64_t base = static_cast<int64_t>(b_full) * x.sN
                             + static_cast<int64_t>(ih) * x.sH
                             + static_cast<int64_t>(iw) * x.sW
                             + ci_off;
          if (vec128) {
            const ulonglong2 q0 = *reinterpret_cast<const ulonglong2*>(x.ptr + base);
            const ulonglong2 q1 = *reinterpret_cast<const ulonglong2*>(x.ptr + base + 2);
            v0 = q0.x; v1 = q0.y; v2 = q1.x; v3 = q1.y;
          } else {
            v0 = static_cast<u64>(x.ptr[base]);
            v1 = static_cast<u64>(x.ptr[base + x.sC]);
            v2 = static_cast<u64>(x.ptr[base + 2 * x.sC]);
            v3 = static_cast<u64>(x.ptr[base + 3 * x.sC]);
          }
        }
      }
      u32 L[8];
      unpack_4u64_to_8u32(v0, v1, v2, v3, L);
      const int off = swiz32_byte_off(m, k4 << 2);
      #pragma unroll
      for (int l = 0; l < 8; ++l) {
        *reinterpret_cast<u32*>(sA + l * 2048 + off) = L[l];
      }
    }
  } else {
    int fh_u[4], fw_u[4], ci_u[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int kk = k_base + u;
      if (kk < K) {
        const int tap = kk / d.CI;
        ci_u[u] = kk - tap * d.CI;
        fh_u[u] = tap / d.FW;
        fw_u[u] = tap - fh_u[u] * d.FW;
      } else {
        ci_u[u] = -1; fh_u[u] = 0; fw_u[u] = 0;
      }
    }

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int m = m_tid + (it << 4);
      int b_full, oh, ow;
      bool m_ok;
      if constexpr (PERM8) {
        const int pix_loc = ((m >> 4) << 3) | (m & 7);
        const int sh_id   = (m >> 3) & 1;
        const int pg      = m0 + pix_loc;
        m_ok = (pg < pix_tot);
        const int bh = m_ok ? (pg / HW_out) : 0;
        const int hw = m_ok ? (pg - bh * HW_out) : 0;
        b_full = bh + sh_id * d.n;
        oh = hw / d.OW;
        ow = hw - oh * d.OW;
      } else {
        const int mg = m0 + m;
        m_ok = (mg < pix_tot);
        b_full = m_ok ? (mg / HW_out) : 0;
        const int hw = m_ok ? (mg - b_full * HW_out) : 0;
        oh = hw / d.OW;
        ow = hw - oh * d.OW;
      }

      u64 v[4] = {0ULL, 0ULL, 0ULL, 0ULL};
      if (m_ok) {
        const int64_t b_off = static_cast<int64_t>(b_full) * x.sN;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
          if (ci_u[u] >= 0) {
            const int ih = oh * d.sh - d.ph + fh_u[u];
            const int iw = ow * d.sw - d.pw + fw_u[u];
            if (ih >= 0 && ih < d.H && iw >= 0 && iw < d.W) {
              v[u] = static_cast<u64>(x.ptr[
                  b_off + static_cast<int64_t>(ci_u[u]) * x.sC
                + static_cast<int64_t>(ih) * x.sH
                + static_cast<int64_t>(iw) * x.sW]);
            }
          }
        }
      }
      u32 L[8];
      unpack_4u64_to_8u32(v[0], v[1], v[2], v[3], L);
      const int off = swiz32_byte_off(m, k4 << 2);
      #pragma unroll
      for (int l = 0; l < 8; ++l) {
        *reinterpret_cast<u32*>(sA + l * 2048 + off) = L[l];
      }
    }
  }
}

__device__ __forceinline__ void conv_load_im2col_4u64_pub(
    u64 (&v)[4], Tensor4DView x, const Conv2DDesc& d,
    int mg, int k_base, bool vec128) {
  const int K = d.CI * d.FH * d.FW;
  const int HW_out = d.OH * d.OW;
  const int M_tot  = 2 * d.n * HW_out;
  v[0] = 0ULL; v[1] = 0ULL; v[2] = 0ULL; v[3] = 0ULL;
  if (mg >= M_tot || k_base >= K) return;
  const int b  = mg / HW_out;
  const int hw = mg - b * HW_out;
  const int oh = hw / d.OW;
  const int ow = hw - oh * d.OW;
  const int64_t b_off = static_cast<int64_t>(b) * x.sN;
  if ((d.CI & 3) == 0) {
    const int tap = k_base / d.CI;
    const int ci0 = k_base - tap * d.CI;
    const int fh  = tap / d.FW;
    const int fw  = tap - fh * d.FW;
    const int ih = oh * d.sh - d.ph + fh;
    const int iw = ow * d.sw - d.pw + fw;
    if (ih >= 0 && ih < d.H && iw >= 0 && iw < d.W) {
      const int64_t p = b_off + static_cast<int64_t>(ih) * x.sH
                      + static_cast<int64_t>(iw) * x.sW
                      + static_cast<int64_t>(ci0) * x.sC;
      if (vec128) {
        const ulonglong2 q0 = *reinterpret_cast<const ulonglong2*>(x.ptr + p);
        const ulonglong2 q1 = *reinterpret_cast<const ulonglong2*>(x.ptr + p + 2);
        v[0] = q0.x; v[1] = q0.y; v[2] = q1.x; v[3] = q1.y;
      } else {
        v[0] = static_cast<u64>(x.ptr[p]);
        v[1] = static_cast<u64>(x.ptr[p + x.sC]);
        v[2] = static_cast<u64>(x.ptr[p + 2 * x.sC]);
        v[3] = static_cast<u64>(x.ptr[p + 3 * x.sC]);
      }
    }
  } else {
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int kk = k_base + u;
      if (kk < K) {
        const int tap = kk / d.CI;
        const int ci  = kk - tap * d.CI;
        const int fh  = tap / d.FW;
        const int fw  = tap - fh * d.FW;
        const int ih = oh * d.sh - d.ph + fh;
        const int iw = ow * d.sw - d.pw + fw;
        if (ih >= 0 && ih < d.H && iw >= 0 && iw < d.W) {
          v[u] = static_cast<u64>(x.ptr[
              b_off + static_cast<int64_t>(ci) * x.sC
            + static_cast<int64_t>(ih) * x.sH
            + static_cast<int64_t>(iw) * x.sW]);
        }
      }
    }
  }
}

__device__ __forceinline__ void conv_load_im2col_4u64_pub_ts_pair(
    u64 (&va)[4], u64 (&vb)[4], Tensor4DView x, const Conv2DDesc& d,
    int bh, int oh, int ow, bool pg_ok, int k_base, bool vec128) {
  va[0] = 0ULL; va[1] = 0ULL; va[2] = 0ULL; va[3] = 0ULL;
  vb[0] = 0ULL; vb[1] = 0ULL; vb[2] = 0ULL; vb[3] = 0ULL;
  const int K = d.CI * d.FH * d.FW;
  if (!pg_ok || k_base >= K) return;
  const int64_t b0_off  = static_cast<int64_t>(bh) * x.sN;
  const int64_t sh1_off = static_cast<int64_t>(d.n) * x.sN;
  if ((d.CI & 3) == 0) {
    const int tap = k_base / d.CI;
    const int ci0 = k_base - tap * d.CI;
    const int fh  = tap / d.FW;
    const int fw  = tap - fh * d.FW;
    const int ih = oh * d.sh - d.ph + fh;
    const int iw = ow * d.sw - d.pw + fw;
    if (ih >= 0 && ih < d.H && iw >= 0 && iw < d.W) {
      const int64_t p0 = b0_off + static_cast<int64_t>(ih) * x.sH
                       + static_cast<int64_t>(iw) * x.sW
                       + static_cast<int64_t>(ci0) * x.sC;
      const int64_t p1 = p0 + sh1_off;
      if (vec128) {
        const ulonglong2 a0 = *reinterpret_cast<const ulonglong2*>(x.ptr + p0);
        const ulonglong2 a1 = *reinterpret_cast<const ulonglong2*>(x.ptr + p0 + 2);
        va[0] = a0.x; va[1] = a0.y; va[2] = a1.x; va[3] = a1.y;
        const ulonglong2 b0 = *reinterpret_cast<const ulonglong2*>(x.ptr + p1);
        const ulonglong2 b1 = *reinterpret_cast<const ulonglong2*>(x.ptr + p1 + 2);
        vb[0] = b0.x; vb[1] = b0.y; vb[2] = b1.x; vb[3] = b1.y;
      } else {
        va[0] = static_cast<u64>(x.ptr[p0]);
        va[1] = static_cast<u64>(x.ptr[p0 + x.sC]);
        va[2] = static_cast<u64>(x.ptr[p0 + 2 * x.sC]);
        va[3] = static_cast<u64>(x.ptr[p0 + 3 * x.sC]);
        vb[0] = static_cast<u64>(x.ptr[p1]);
        vb[1] = static_cast<u64>(x.ptr[p1 + x.sC]);
        vb[2] = static_cast<u64>(x.ptr[p1 + 2 * x.sC]);
        vb[3] = static_cast<u64>(x.ptr[p1 + 3 * x.sC]);
      }
    }
  } else {
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int kk = k_base + u;
      if (kk < K) {
        const int tap = kk / d.CI;
        const int ci  = kk - tap * d.CI;
        const int fh  = tap / d.FW;
        const int fw  = tap - fh * d.FW;
        const int ih = oh * d.sh - d.ph + fh;
        const int iw = ow * d.sw - d.pw + fw;
        if (ih >= 0 && ih < d.H && iw >= 0 && iw < d.W) {
          const int64_t p0 = b0_off + static_cast<int64_t>(ci) * x.sC
                           + static_cast<int64_t>(ih) * x.sH
                           + static_cast<int64_t>(iw) * x.sW;
          va[u] = static_cast<u64>(x.ptr[p0]);
          vb[u] = static_cast<u64>(x.ptr[p0 + sh1_off]);
        }
      }
    }
  }
}

template <bool USE_TS>
__device__ __forceinline__ void load_pub_1slice_direct_rs(
    u32 (&rA_lo)[4][4], u32 (&rA_hi)[4][4],
    Tensor4DView x, const Conv2DDesc& d, int m0, int kt, int tid) {
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int t4   = lane & 3;
  const int k_base0 = (kt << 5) + (t4 << 2);
  const int k_base1 = k_base0 + 16;
  const bool vec128 = in_is_vec128_nhwc(x);

  u64 va0[4], vb0[4], va1[4], vb1[4];
  if constexpr (USE_TS) {
    const int HW_out  = d.OH * d.OW;
    const int pix_tot = d.n * HW_out;
    const int pg      = m0 + (warp << 3) + g;
    const bool pg_ok  = (pg < pix_tot);
    const int bh = pg_ok ? (pg / HW_out) : 0;
    const int hw = pg_ok ? (pg - bh * HW_out) : 0;
    const int oh = hw / d.OW;
    const int ow = hw - oh * d.OW;
    conv_load_im2col_4u64_pub_ts_pair(va0, vb0, x, d, bh, oh, ow, pg_ok, k_base0, vec128);
    conv_load_im2col_4u64_pub_ts_pair(va1, vb1, x, d, bh, oh, ow, pg_ok, k_base1, vec128);
  } else {
    const int mg0 = m0 + (warp << 4) + g;
    const int mg1 = mg0 + 8;
    conv_load_im2col_4u64_pub(va0, x, d, mg0, k_base0, vec128);
    conv_load_im2col_4u64_pub(vb0, x, d, mg1, k_base0, vec128);
    conv_load_im2col_4u64_pub(va1, x, d, mg0, k_base1, vec128);
    conv_load_im2col_4u64_pub(vb1, x, d, mg1, k_base1, vec128);
  }

  transpose_4x4_bytes((u32)va0[0], (u32)va0[1], (u32)va0[2], (u32)va0[3],
                      rA_lo[0][0], rA_lo[1][0], rA_lo[2][0], rA_lo[3][0]);
  transpose_4x4_bytes((u32)(va0[0] >> 32), (u32)(va0[1] >> 32), (u32)(va0[2] >> 32), (u32)(va0[3] >> 32),
                      rA_hi[0][0], rA_hi[1][0], rA_hi[2][0], rA_hi[3][0]);
  transpose_4x4_bytes((u32)vb0[0], (u32)vb0[1], (u32)vb0[2], (u32)vb0[3],
                      rA_lo[0][1], rA_lo[1][1], rA_lo[2][1], rA_lo[3][1]);
  transpose_4x4_bytes((u32)(vb0[0] >> 32), (u32)(vb0[1] >> 32), (u32)(vb0[2] >> 32), (u32)(vb0[3] >> 32),
                      rA_hi[0][1], rA_hi[1][1], rA_hi[2][1], rA_hi[3][1]);

  transpose_4x4_bytes((u32)va1[0], (u32)va1[1], (u32)va1[2], (u32)va1[3],
                      rA_lo[0][2], rA_lo[1][2], rA_lo[2][2], rA_lo[3][2]);
  transpose_4x4_bytes((u32)(va1[0] >> 32), (u32)(va1[1] >> 32), (u32)(va1[2] >> 32), (u32)(va1[3] >> 32),
                      rA_hi[0][2], rA_hi[1][2], rA_hi[2][2], rA_hi[3][2]);
  transpose_4x4_bytes((u32)vb1[0], (u32)vb1[1], (u32)vb1[2], (u32)vb1[3],
                      rA_lo[0][3], rA_lo[1][3], rA_lo[2][3], rA_lo[3][3]);
  transpose_4x4_bytes((u32)(vb1[0] >> 32), (u32)(vb1[1] >> 32), (u32)(vb1[2] >> 32), (u32)(vb1[3] >> 32),
                      rA_hi[0][3], rA_hi[1][3], rA_hi[2][3], rA_hi[3][3]);
}

template <int SPLIT_K_MODE>
__device__ __forceinline__ void store_pub_elem(
    Tensor4DMutView out, int64_t* __restrict__ split_ws,
    int b, int co, int oh, int ow, const Conv2DDesc& d,
    int sk_id, u64 val, const int64_t* __restrict__ bias) {
  static_assert(SPLIT_K_MODE == 1, "SPLIT_K_MODE must be 1");
  if (bias && sk_id == 0 && b < d.n) val += static_cast<u64>(bias[co]);
  u64* dst = reinterpret_cast<u64*>(&out.ptr[
      static_cast<int64_t>(b) * out.sN
    + static_cast<int64_t>(co) * out.sC
    + static_cast<int64_t>(oh) * out.sH
    + static_cast<int64_t>(ow) * out.sW]);
  atomicAdd(dst, val);
}

// Store two channels, with an optional bias on share 0
__device__ __forceinline__ void store_pair_co_pub(
    Tensor4DMutView out, int64_t out_pix, int b, int n, int co_base, int CO,
    u64 v0, u64 v1, bool pix_ok, bool vec_out, const int64_t* __restrict__ bias) {
  if (!pix_ok) return;
  if (bias && b < n) {
    if (co_base < CO)     v0 += static_cast<u64>(bias[co_base]);
    if (co_base + 1 < CO) v1 += static_cast<u64>(bias[co_base + 1]);
  }
  store_pair_co(out, out_pix, co_base, CO, v0, v1, true, vec_out);
}

template <class RNG, int LVLS, bool USE_TS, int SPLIT_K_MODE, bool TS1 = false>
__global__ void __launch_bounds__(128)
conv_pub_colpack16_wgmma_kernel(
    Tensor4DView x, const s8* __restrict__ w_packed,
    Tensor4DMutView out, int64_t* __restrict__ split_ws,
    Conv2DDesc d, int log2_div, int split_k,
    u64 seed_ts, const int64_t* __restrict__ sd, int64_t sbase,
    const int64_t* __restrict__ bias = nullptr) {
  MaskBlock<RNG> mblk;
  if constexpr (USE_TS) {
    if (sd) seed_ts = static_cast<u64>(sd[sbase]);
  }

  extern __shared__ u8 dyn_smem[];
  u8* base = align256_smem(dyn_smem + mask_smem<RNG>::words * sizeof(unsigned int));

  constexpr int B_TILE_BYTES = 16 * LVLS * 32;
  constexpr int B_PAD_BYTES  = (B_TILE_BYTES + 255) & ~255;
  s8* sB0 = reinterpret_cast<s8*>(base);
  s8* sB1 = reinterpret_cast<s8*>(base + B_PAD_BYTES);
  u8* sA  = base + 2 * B_PAD_BYTES;

  const int tid    = threadIdx.x;
  const int co_t   = blockIdx.x;
  const int m_tile = blockIdx.y;
  const int sk_id  = blockIdx.z;

  const int m0  = USE_TS ? (m_tile << 5) : (m_tile << 6);
  const int co0 = co_t << 4;
  const int K_tiles = (d.CI * d.FH * d.FW + 31) >> 5;
  const int kt_per_sk = (K_tiles + split_k - 1) / split_k;
  const int kt_beg = sk_id * kt_per_sk;
  const int kt_end = (kt_beg + kt_per_sk < K_tiles) ? (kt_beg + kt_per_sk) : K_tiles;
  if (kt_beg >= kt_end) return;

  const s8* w_co_base = w_packed + static_cast<size_t>(co_t) * K_tiles * B_TILE_BYTES;

  constexpr int R_MAIN = 8 * LVLS; // 16 for LVLS=2, 24 for LVLS=3
  u32 D0[R_MAIN], D1[R_MAIN], D2[R_MAIN], D3[R_MAIN], D4[R_MAIN], D5[R_MAIN];
  u32 D6[16], D7[8];

  cp_async_tile_128t<B_TILE_BYTES>(sB0, w_co_base + static_cast<size_t>(kt_beg) * B_TILE_BYTES, tid);
  cp_async_commit();

  const uint64_t desc_b0 = make_desc_sw32(sB0);
  const uint64_t desc_b1 = make_desc_sw32(sB1);

  if ((kt_end - kt_beg) == 1) {
    u32 rA_lo[4][4], rA_hi[4][4];
    load_pub_1slice_direct_rs<USE_TS>(rA_lo, rA_hi, x, d, m0, kt_beg, tid);
    cp_async_wait<0>();
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 4; ++i) fence_rA(rA_lo[i]);
    fence_regs(D0); fence_regs(D1); fence_regs(D2); fence_regs(D3);
    wg_arrive();
    if constexpr (LVLS == 3) {
      wgmma_64x48x32_u8s8_rs(D0, rA_lo[0], desc_b0, ScaleOut::Zero);
      wgmma_64x48x32_u8s8_rs(D1, rA_lo[1], desc_b0, ScaleOut::Zero);
      wgmma_64x48x32_u8s8_rs(D2, rA_lo[2], desc_b0, ScaleOut::Zero);
      wgmma_64x48x32_u8s8_rs(D3, rA_lo[3], desc_b0, ScaleOut::Zero);
    } else {
      wgmma_64x32x32_u8s8_rs(D0, rA_lo[0], desc_b0, ScaleOut::Zero);
      wgmma_64x32x32_u8s8_rs(D1, rA_lo[1], desc_b0, ScaleOut::Zero);
      wgmma_64x32x32_u8s8_rs(D2, rA_lo[2], desc_b0, ScaleOut::Zero);
      wgmma_64x32x32_u8s8_rs(D3, rA_lo[3], desc_b0, ScaleOut::Zero);
    }
    wg_commit();

    #pragma unroll
    for (int i = 0; i < 4; ++i) fence_rA(rA_hi[i]);
    fence_regs(D4); fence_regs(D5); fence_regs(D6); fence_regs(D7);
    wg_arrive();
    if constexpr (LVLS == 3) {
      wgmma_64x48x32_u8s8_rs(D4, rA_hi[0], desc_b0, ScaleOut::Zero);
      wgmma_64x48x32_u8s8_rs(D5, rA_hi[1], desc_b0, ScaleOut::Zero);
    } else {
      wgmma_64x32x32_u8s8_rs(D4, rA_hi[0], desc_b0, ScaleOut::Zero);
      wgmma_64x32x32_u8s8_rs(D5, rA_hi[1], desc_b0, ScaleOut::Zero);
    }
    wgmma_64x32x32_u8s8_rs(D6, rA_hi[2], desc_b0, ScaleOut::Zero);
    wgmma_64x16x32_u8s8_rs(D7, rA_hi[3], desc_b0, ScaleOut::Zero);
    wg_commit();
    wg_wait<0>();
    fence_regs(D0); fence_regs(D1); fence_regs(D2); fence_regs(D3);
    fence_regs(D4); fence_regs(D5); fence_regs(D6); fence_regs(D7);
  } else {
    #pragma unroll
    for (int q = 0; q < R_MAIN; ++q) {
      D0[q] = 0u; D1[q] = 0u; D2[q] = 0u; D3[q] = 0u; D4[q] = 0u; D5[q] = 0u;
    }
    #pragma unroll
    for (int q = 0; q < 16; ++q) D6[q] = 0u;
    #pragma unroll
    for (int q = 0; q < 8; ++q)  D7[q] = 0u;

    #pragma unroll 1
    for (int kt = kt_beg; kt < kt_end; ++kt) {
      const int loc = kt - kt_beg;
      const int cur = loc & 1;
      const uint64_t desc_b = (cur == 0) ? desc_b0 : desc_b1;
      s8* sB_nxt = (cur == 0) ? sB1 : sB0;

      stage_im2col_slice_pub_to_sA<USE_TS>(sA, x, d, m0, kt, tid);
      cp_async_wait<0>();
      __syncthreads();

      if (kt + 1 < kt_end) {
        cp_async_tile_128t<B_TILE_BYTES>(sB_nxt, w_co_base + static_cast<size_t>(kt + 1) * B_TILE_BYTES, tid);
        cp_async_commit();
      }

      u32 rA[2][4];
      #define EMIT_CP_MAIN(IDX, DARR)                                                   \
        do {                                                                            \
          constexpr int buf__ = (IDX) & 1;                                              \
          if constexpr ((IDX) >= 2) wg_wait<1>();                                       \
          load_rA_sw32_ldsm(rA[buf__], sA + (IDX) * 2048, tid);                         \
          fence_rA(rA[buf__]);                                                          \
          fence_regs(DARR);                                                             \
          wg_arrive();                                                                  \
          if constexpr (LVLS == 3) wgmma_64x48x32_u8s8_rs(DARR, rA[buf__], desc_b, ScaleOut::One); \
          else                     wgmma_64x32x32_u8s8_rs(DARR, rA[buf__], desc_b, ScaleOut::One); \
          wg_commit();                                                                  \
          fence_regs(DARR);                                                             \
        } while (0)

      EMIT_CP_MAIN(0, D0);
      EMIT_CP_MAIN(1, D1);
      EMIT_CP_MAIN(2, D2);
      EMIT_CP_MAIN(3, D3);
      EMIT_CP_MAIN(4, D4);
      EMIT_CP_MAIN(5, D5);
      {
        wg_wait<1>();
        load_rA_sw32_ldsm(rA[0], sA + 6 * 2048, tid);
        fence_rA(rA[0]); fence_regs(D6);
        wg_arrive();
        wgmma_64x32x32_u8s8_rs(D6, rA[0], desc_b, ScaleOut::One);
        wg_commit();
        fence_regs(D6);
      }
      {
        wg_wait<1>();
        load_rA_sw32_ldsm(rA[1], sA + 7 * 2048, tid);
        fence_rA(rA[1]); fence_regs(D7);
        wg_arrive();
        wgmma_64x16x32_u8s8_rs(D7, rA[1], desc_b, ScaleOut::One);
        wg_commit();
        fence_regs(D7);
      }
      #undef EMIT_CP_MAIN
      wg_wait<0>();
      if (kt + 1 < kt_end) __syncthreads();
    }
  }

  u64 vals[8];
  #pragma unroll
  for (int r = 0; r < 8; ++r) {
    u32 s0, s1, s2, s3, s4, s5, s6, s7;
    if constexpr (LVLS == 3) {
      s0 = D0[r];
      s1 = D0[8 + r]  + D1[r];
      s2 = D0[16 + r] + D1[8 + r]  + D2[r];
      s3 = D1[16 + r] + D2[8 + r]  + D3[r];
      s4 = D2[16 + r] + D3[8 + r]  + D4[r];
      s5 = D3[16 + r] + D4[8 + r]  + D5[r];
      s6 = D4[16 + r] + D5[8 + r]  + D6[r];
      s7 = D5[16 + r] + D6[8 + r]  + D7[r];
    } else {
      s0 = D0[r];
      s1 = D0[8 + r] + D1[r];
      s2 = D1[8 + r] + D2[r];
      s3 = D2[8 + r] + D3[r];
      s4 = D3[8 + r] + D4[r];
      s5 = D4[8 + r] + D5[r];
      s6 = D5[8 + r] + D6[r];
      s7 = D6[8 + r] + D7[r];
    }
    vals[r] = horner_s32_to_u64(s0, s1, s2, s3, s4, s5, s6, s7);
  }

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int t    = lane & 3;
  const int HW_out = d.OH * d.OW;

  if constexpr (USE_TS) {
    const int pix_tot = d.n * HW_out;
    const int pg = m0 + (warp << 3) + g;
    const bool vec_out = out_is_vec128_nhwc(out);
    if (pg < pix_tot) {
      unsigned int w1[4];
      if constexpr (!conv_is_hwfifo<RNG>::value) {
        RNG st;
        mask_init(&st, mblk, seed_ts,
                  (static_cast<u64>(m_tile) * gridDim.x + co_t) * 128ULL + static_cast<u64>(tid), 0);
        #pragma unroll
        for (int i = 0; i < 4; ++i) w1[i] = curand(&st);
      }
      const int bh = pg / HW_out;
      const int hw = pg - bh * HW_out;
      const int oh = hw / d.OW;
      const int ow = hw - oh * d.OW;
      const u64 e_pix = (static_cast<u64>(bh) * d.OH + oh) * d.OW + ow;
      const int64_t o0_pix = static_cast<int64_t>(bh) * out.sN
                           + static_cast<int64_t>(oh) * out.sH
                           + static_cast<int64_t>(ow) * out.sW;
      const int64_t o1_pix = o0_pix + static_cast<int64_t>(d.n) * out.sN;

      #pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int co_base = co0 + (c << 3) + (t << 1);
        const int r0_a = (c << 2);
        const int r0_b = r0_a + 1;
        u64 o0_a = 0ULL, o1_a = 0ULL, o0_b = 0ULL, o1_b = 0ULL;
        if (co_base < d.CO) {
          const u64 key = e_pix * static_cast<u64>(d.CO) + static_cast<u64>(co_base);
          u64 q0, q1;
          if constexpr (conv_is_hwfifo<RNG>::value) conv_ts1_pair<RNG>(mblk, seed_ts, key, vals[r0_a], vals[r0_a + 2], log2_div, &q0, &q1);
          else                                      ts::ts1_biased(w1[2 * c], vals[r0_a], vals[r0_a + 2], log2_div, &q0, &q1);
          o0_a = q0 + (bias ? static_cast<u64>(bias[co_base]) : 0ULL);
          o1_a = q1;
        }
        if (co_base + 1 < d.CO) {
          const u64 key = e_pix * static_cast<u64>(d.CO) + static_cast<u64>(co_base + 1);
          u64 q0, q1;
          if constexpr (conv_is_hwfifo<RNG>::value) conv_ts1_pair<RNG>(mblk, seed_ts, key, vals[r0_b], vals[r0_b + 2], log2_div, &q0, &q1);
          else                                      ts::ts1_biased(w1[2 * c + 1], vals[r0_b], vals[r0_b + 2], log2_div, &q0, &q1);
          o0_b = q0 + (bias ? static_cast<u64>(bias[co_base + 1]) : 0ULL);
          o1_b = q1;
        }
        store_pair_co(out, o0_pix, co_base, d.CO, o0_a, o0_b, true, vec_out);
        store_pair_co(out, o1_pix, co_base, d.CO, o1_a, o1_b, true, vec_out);
      }
    }
  } else if constexpr (SPLIT_K_MODE == 0) {
    const int M_tot = 2 * d.n * HW_out;
    const bool vec_out = out_is_vec128_nhwc(out);
    #pragma unroll
    for (int cv = 0; cv < 4; ++cv) {
      const int r0 = cv << 1;
      int row, col0;
      clayout_coord(tid, r0, row, col0);
      const int mg = m0 + row;
      if (mg < M_tot) {
        const int b  = mg / HW_out;
        const int hw = mg - b * HW_out;
        const int oh = hw / d.OW;
        const int ow = hw - oh * d.OW;
        const int64_t out_pix = static_cast<int64_t>(b) * out.sN
                              + static_cast<int64_t>(oh) * out.sH
                              + static_cast<int64_t>(ow) * out.sW;
        store_pair_co_pub(out, out_pix, b, d.n, co0 + col0, d.CO, vals[r0], vals[r0 + 1], true, vec_out, bias);
      }
    }
  } else {
    const int M_tot = 2 * d.n * HW_out;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      int row, col;
      clayout_coord(tid, r, row, col);
      const int mg = m0 + row;
      const int co = co0 + col;
      if (mg < M_tot && co < d.CO) {
        const int b  = mg / HW_out;
        const int hw = mg - b * HW_out;
        const int oh = hw / d.OW;
        const int ow = hw - oh * d.OW;
        store_pub_elem<SPLIT_K_MODE>(out, split_ws, b, co, oh, ow, d, sk_id, vals[r], bias);
      }
    }
  }
}

template <int LVLS>
__global__ void __launch_bounds__(128)
conv3x3_pub_ci3_colpack16_kernel(
    Tensor4DView x, const s8* __restrict__ w_packed, Tensor4DMutView out,
    Conv2DDesc d, const int64_t* __restrict__ bias = nullptr) {
  extern __shared__ u8 dyn_smem[];
  u8* base = align256_smem(dyn_smem);
  constexpr int B_TILE_BYTES = 16 * LVLS * 32;
  constexpr int B_PAD_BYTES  = (B_TILE_BYTES + 255) & ~255;
  s8*  sB0 = reinterpret_cast<s8*>(base);
  u8*  sA  = base + B_PAD_BYTES;
  u64* sX  = reinterpret_cast<u64*>(base + B_PAD_BYTES + 16384);

  const int tid     = threadIdx.x;
  const int co_t    = blockIdx.x;
  const int tile_hw = blockIdx.y;
  const int b       = blockIdx.z;
  const int tw  = (d.OW + 7) >> 3;
  const int oh0 = (tile_hw / tw) << 3;
  const int ow0 = (tile_hw % tw) << 3;
  const int co0 = co_t << 4;

  cp_async_tile_128t<B_TILE_BYTES>(sB0, w_packed + static_cast<size_t>(co_t) * B_TILE_BYTES, tid);
  cp_async_commit();
  stage_patch10x10_ci3_to_sA(sA, sX, x, b, oh0, ow0, d.H, d.W, tid);
  cp_async_wait<0>();
  __syncthreads();

  const uint64_t desc_b = make_desc_sw32(sB0);
  constexpr int R_MAIN = 8 * LVLS;
  u32 D0[R_MAIN], D1[R_MAIN], D2[R_MAIN], D3[R_MAIN], D4[R_MAIN], D5[R_MAIN];
  u32 D6[16], D7[8];

  u32 rA[2][4];
  #define EMIT_CI3_CP(IDX, DARR)                                                    \
    do {                                                                            \
      constexpr int buf__ = (IDX) & 1;                                              \
      if constexpr ((IDX) >= 2) wg_wait<1>();                                       \
      load_rA_sw32_ldsm(rA[buf__], sA + (IDX) * 2048, tid);                         \
      fence_rA(rA[buf__]); fence_regs(DARR);                                        \
      wg_arrive();                                                                  \
      if constexpr (LVLS == 3) wgmma_64x48x32_u8s8_rs(DARR, rA[buf__], desc_b, ScaleOut::Zero); \
      else                     wgmma_64x32x32_u8s8_rs(DARR, rA[buf__], desc_b, ScaleOut::Zero); \
      wg_commit(); fence_regs(DARR);                                                \
    } while (0)
  EMIT_CI3_CP(0, D0); EMIT_CI3_CP(1, D1); EMIT_CI3_CP(2, D2);
  EMIT_CI3_CP(3, D3); EMIT_CI3_CP(4, D4); EMIT_CI3_CP(5, D5);
  {
    wg_wait<1>(); load_rA_sw32_ldsm(rA[0], sA + 6 * 2048, tid);
    fence_rA(rA[0]); fence_regs(D6); wg_arrive();
    wgmma_64x32x32_u8s8_rs(D6, rA[0], desc_b, ScaleOut::Zero);
    wg_commit(); fence_regs(D6);
  }
  {
    wg_wait<1>(); load_rA_sw32_ldsm(rA[1], sA + 7 * 2048, tid);
    fence_rA(rA[1]); fence_regs(D7); wg_arrive();
    wgmma_64x16x32_u8s8_rs(D7, rA[1], desc_b, ScaleOut::Zero);
    wg_commit(); fence_regs(D7);
  }
  #undef EMIT_CI3_CP
  wg_wait<0>();

  u64 vals[8];
  #pragma unroll
  for (int r = 0; r < 8; ++r) {
    u32 s0, s1, s2, s3, s4, s5, s6, s7;
    if constexpr (LVLS == 3) {
      s0 = D0[r]; s1 = D0[8+r]+D1[r]; s2 = D0[16+r]+D1[8+r]+D2[r];
      s3 = D1[16+r]+D2[8+r]+D3[r]; s4 = D2[16+r]+D3[8+r]+D4[r];
      s5 = D3[16+r]+D4[8+r]+D5[r]; s6 = D4[16+r]+D5[8+r]+D6[r];
      s7 = D5[16+r]+D6[8+r]+D7[r];
    } else {
      s0 = D0[r]; s1 = D0[8+r]+D1[r]; s2 = D1[8+r]+D2[r]; s3 = D2[8+r]+D3[r];
      s4 = D3[8+r]+D4[r]; s5 = D4[8+r]+D5[r]; s6 = D5[8+r]+D6[r]; s7 = D6[8+r]+D7[r];
    }
    vals[r] = horner_s32_to_u64(s0, s1, s2, s3, s4, s5, s6, s7);
  }

  const bool vec_out = out_is_vec128_nhwc(out);
  #pragma unroll
  for (int cv = 0; cv < 4; ++cv) {
    const int r0 = cv << 1;
    int row, col0;
    clayout_coord(tid, r0, row, col0);
    const int oh = oh0 + (row >> 3);
    const int ow = ow0 + (row & 7);
    const int64_t out_pix = static_cast<int64_t>(b) * out.sN
                          + static_cast<int64_t>(oh) * out.sH
                          + static_cast<int64_t>(ow) * out.sW;
    store_pair_co_pub(out, out_pix, b, d.n, co0 + col0, d.CO,
                      vals[r0], vals[r0 + 1], (oh < d.OH && ow < d.OW), vec_out, bias);
  }
}

template <int CI_SPEC, int LVLS, bool COLPACK16, int NWG = 1>
__global__ void __launch_bounds__(NWG * 128)
conv3x3_pub_sX8_wgmma_kernel(
    Tensor4DView x, const s8* __restrict__ w_packed, Tensor4DMutView out,
    Conv2DDesc d, const int64_t* __restrict__ bias = nullptr) {
  static_assert(NWG == 1 || (NWG == 4), "one or four warpgroups");
  constexpr int NTHREADS     = NWG * 128;
  constexpr int K_TILES      = (CI_SPEC * 9 + 31) / 32;
  constexpr int CO_TILE      = 16;
  constexpr int B_TILE_BYTES = CO_TILE * LVLS * 32;
  constexpr int B_PAD_BYTES  = (B_TILE_BYTES + 255) & ~255;
  constexpr bool PRELOAD_ALL_B = (NWG > 1) || (CI_SPEC == 16) || (CI_SPEC == 32);
  constexpr int B_AREA_BYTES = PRELOAD_ALL_B ? (K_TILES * B_TILE_BYTES) : (2 * B_PAD_BYTES);

  extern __shared__ u8 dyn_smem[];
  u8*  base = align256_smem(dyn_smem);
  s8*  sB0  = reinterpret_cast<s8*>(base);
  s8*  sB1  = reinterpret_cast<s8*>(base + B_PAD_BYTES);
  u32* sX8  = reinterpret_cast<u32*>(base + B_AREA_BYTES);

  const int tid     = threadIdx.x;
  const int wg      = (NWG > 1) ? (tid >> 7) : 0;
  const int wg_tid  = (NWG > 1) ? (tid & 127) : tid;
  const int co_t    = blockIdx.x;
  const int tile_hw = blockIdx.y;
  const int b       = blockIdx.z; // 0 .. 2*n - 1

  const int tw  = (d.OW + 7) >> 3;
  const int oh0 = (tile_hw / tw) << 3;
  const int ow0 = (tile_hw % tw) << 3;
  const int co0 = co_t * CO_TILE;

  const s8* w_co_base = w_packed + static_cast<size_t>(co_t) * K_TILES * B_TILE_BYTES;

  if constexpr (PRELOAD_ALL_B) {
    cp_async_tile<K_TILES * B_TILE_BYTES, NTHREADS>(sB0, w_co_base, tid);
  } else {
    cp_async_tile<B_TILE_BYTES, NTHREADS>(sB0, w_co_base, tid);
  }
  cp_async_commit();
  stage_patch_to_sX8<CI_SPEC, NTHREADS>(sX8, x, b, oh0, ow0, d.H, d.W, tid);
  cp_async_wait<0>();
  __syncthreads();

  const uint64_t desc_b0 = make_desc_sw32(sB0);
  const uint64_t desc_b1 = make_desc_sw32(sB1);

  if constexpr (NWG > 1) {
    u32 S[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      #pragma unroll
      for (int r = 0; r < 8; ++r) S[i][r] = 0u;
    }

    #pragma unroll 1
    for (int kt = wg; kt < K_TILES; kt += NWG) {
      const uint64_t desc_b = desc_b0 + static_cast<uint64_t>((kt * B_TILE_BYTES) >> 4);
      u32 rA[2][4];
      #pragma unroll
      for (int dd = 0; dd < 8; ++dd) fence_regs(S[dd]);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int buf = i & 1;
        if (i >= 2) wg_wait<1>();
        load_rA_from_sX8<CI_SPEC>(rA[buf], sX8, kt, i, wg_tid);
        fence_rA(rA[buf]);
        wg_arrive();
        #pragma unroll
        for (int j = 0; j < LVLS; ++j) {
          if (i + j < 8) {
            wgmma_64x16x32_u8s8_rs(S[i + j], rA[buf], desc_b + static_cast<uint64_t>(j * 32), ScaleOut::One);
          }
        }
        wg_commit();
      }
      wg_wait<0>();
      #pragma unroll
      for (int dd = 0; dd < 8; ++dd) fence_regs(S[dd]);
    }

    u64 vals[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      vals[r] = horner_s32_to_u64(
          S[0][r], S[1][r], S[2][r], S[3][r],
          S[4][r], S[5][r], S[6][r], S[7][r]);
    }

    u32* sRed = reinterpret_cast<u32*>(base + B_AREA_BYTES + CI_SPEC * 800);
    if (wg > 0) {
      u32* my_lo = sRed + (wg - 1) * (16 * 128);
      u32* my_hi = my_lo + (8 * 128);
      #pragma unroll
      for (int r = 0; r < 8; ++r) {
        my_lo[(r << 7) + wg_tid] = static_cast<u32>(vals[r]);
        my_hi[(r << 7) + wg_tid] = static_cast<u32>(vals[r] >> 32);
      }
    }
    __syncthreads();

    if (wg == 0) {
      #pragma unroll
      for (int w = 0; w < NWG - 1; ++w) {
        const u32* src_lo = sRed + w * (16 * 128);
        const u32* src_hi = src_lo + (8 * 128);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
          vals[r] += (static_cast<u64>(src_hi[(r << 7) + wg_tid]) << 32)
                   | static_cast<u64>(src_lo[(r << 7) + wg_tid]);
        }
      }
      const bool vec_out = out_is_vec128_nhwc(out);
      #pragma unroll
      for (int cv = 0; cv < 4; ++cv) {
        const int r0_c = cv << 1;
        int row, col0;
        clayout_coord(wg_tid, r0_c, row, col0);
        const int oh = oh0 + (row >> 3);
        const int ow = ow0 + (row & 7);
        const int64_t out_pix = static_cast<int64_t>(b) * out.sN
                              + static_cast<int64_t>(oh) * out.sH
                              + static_cast<int64_t>(ow) * out.sW;
        store_pair_co_pub(out, out_pix, b, d.n, co0 + col0, d.CO,
                          vals[r0_c], vals[r0_c + 1], (oh < d.OH && ow < d.OW), vec_out, bias);
      }
    }
  } else {
    constexpr int R_MAIN = 8 * LVLS;
    u32 D0[R_MAIN], D1[R_MAIN], D2[R_MAIN], D3[R_MAIN], D4[R_MAIN], D5[R_MAIN];
    u32 D6[16], D7[8];

    if constexpr (PRELOAD_ALL_B && CI_SPEC == 16) {
      static_assert(K_TILES == 5, "CI_SPEC=16 3x3 has exactly 5 K_tiles");
      u32 rA[2][4];
      #define EMIT_SX8_CP_PRE(KT, IDX, DARR)                                              \
        do {                                                                              \
          constexpr int buf__ = (IDX) & 1;                                                \
          if constexpr ((KT) > 0 || (IDX) >= 2) wg_wait<1>();                             \
          load_rA_from_sX8<16>(rA[buf__], sX8, (KT), (IDX), tid);                         \
          fence_rA(rA[buf__]);                                                            \
          fence_regs(DARR);                                                               \
          wg_arrive();                                                                    \
          constexpr ScaleOut sc__ = ((KT) == 0) ? ScaleOut::Zero : ScaleOut::One;         \
          if constexpr (LVLS == 3) wgmma_64x48x32_u8s8_rs(DARR, rA[buf__], desc_b__, sc__); \
          else                     wgmma_64x32x32_u8s8_rs(DARR, rA[buf__], desc_b__, sc__); \
          wg_commit();                                                                    \
          fence_regs(DARR);                                                               \
        } while (0)
      #define EMIT_SX8_KT(KT)                                                             \
        do {                                                                              \
          const uint64_t desc_b__ = desc_b0 + static_cast<uint64_t>(((KT) * B_TILE_BYTES) >> 4); \
          constexpr ScaleOut sc67__ = ((KT) == 0) ? ScaleOut::Zero : ScaleOut::One;       \
          EMIT_SX8_CP_PRE(KT, 0, D0);                                                     \
          EMIT_SX8_CP_PRE(KT, 1, D1);                                                     \
          EMIT_SX8_CP_PRE(KT, 2, D2);                                                     \
          EMIT_SX8_CP_PRE(KT, 3, D3);                                                     \
          EMIT_SX8_CP_PRE(KT, 4, D4);                                                     \
          EMIT_SX8_CP_PRE(KT, 5, D5);                                                     \
          {                                                                               \
            wg_wait<1>();                                                                 \
            load_rA_from_sX8<16>(rA[0], sX8, (KT), 6, tid);                               \
            fence_rA(rA[0]); fence_regs(D6);                                              \
            wg_arrive();                                                                  \
            wgmma_64x32x32_u8s8_rs(D6, rA[0], desc_b__, sc67__);                          \
            wg_commit(); fence_regs(D6);                                                  \
          }                                                                               \
          {                                                                               \
            wg_wait<1>();                                                                 \
            load_rA_from_sX8<16>(rA[1], sX8, (KT), 7, tid);                               \
            fence_rA(rA[1]); fence_regs(D7);                                              \
            wg_arrive();                                                                  \
            wgmma_64x16x32_u8s8_rs(D7, rA[1], desc_b__, sc67__);                          \
            wg_commit(); fence_regs(D7);                                                  \
          }                                                                               \
        } while (0)

      EMIT_SX8_KT(0);
      EMIT_SX8_KT(1);
      EMIT_SX8_KT(2);
      EMIT_SX8_KT(3);
      EMIT_SX8_KT(4);
      #undef EMIT_SX8_KT
      #undef EMIT_SX8_CP_PRE
      wg_wait<0>();
    } else {
      #pragma unroll
      for (int q = 0; q < R_MAIN; ++q) {
        D0[q] = 0u; D1[q] = 0u; D2[q] = 0u; D3[q] = 0u; D4[q] = 0u; D5[q] = 0u;
      }
      #pragma unroll
      for (int q = 0; q < 16; ++q) D6[q] = 0u;
      #pragma unroll
      for (int q = 0; q < 8; ++q)  D7[q] = 0u;

      #pragma unroll 1
      for (int kt = 0; kt < K_TILES; ++kt) {
        uint64_t desc_b;
        if constexpr (PRELOAD_ALL_B) {
          desc_b = desc_b0 + static_cast<uint64_t>((kt * B_TILE_BYTES) >> 4);
        } else {
          const int cur = kt & 1;
          desc_b = (cur == 0) ? desc_b0 : desc_b1;
          s8* sB_nxt = (cur == 0) ? sB1 : sB0;
          if (kt + 1 < K_TILES) {
            cp_async_tile_128t<B_TILE_BYTES>(sB_nxt, w_co_base + static_cast<size_t>(kt + 1) * B_TILE_BYTES, tid);
            cp_async_commit();
          }
        }
        u32 rA[2][4];
        #define EMIT_SX8_CP(IDX, DARR)                                                    \
          do {                                                                            \
            constexpr int buf__ = (IDX) & 1;                                              \
            if constexpr ((IDX) >= 2) wg_wait<1>();                                       \
            load_rA_from_sX8<CI_SPEC>(rA[buf__], sX8, kt, (IDX), tid);                    \
            fence_rA(rA[buf__]);                                                          \
            fence_regs(DARR);                                                             \
            wg_arrive();                                                                  \
            if constexpr (LVLS == 3) wgmma_64x48x32_u8s8_rs(DARR, rA[buf__], desc_b, ScaleOut::One); \
            else                     wgmma_64x32x32_u8s8_rs(DARR, rA[buf__], desc_b, ScaleOut::One); \
            wg_commit();                                                                  \
            fence_regs(DARR);                                                             \
          } while (0)

        EMIT_SX8_CP(0, D0); EMIT_SX8_CP(1, D1); EMIT_SX8_CP(2, D2);
        EMIT_SX8_CP(3, D3); EMIT_SX8_CP(4, D4); EMIT_SX8_CP(5, D5);
        {
          wg_wait<1>();
          load_rA_from_sX8<CI_SPEC>(rA[0], sX8, kt, 6, tid);
          fence_rA(rA[0]); fence_regs(D6);
          wg_arrive();
          wgmma_64x32x32_u8s8_rs(D6, rA[0], desc_b, ScaleOut::One);
          wg_commit(); fence_regs(D6);
        }
        {
          wg_wait<1>();
          load_rA_from_sX8<CI_SPEC>(rA[1], sX8, kt, 7, tid);
          fence_rA(rA[1]); fence_regs(D7);
          wg_arrive();
          wgmma_64x16x32_u8s8_rs(D7, rA[1], desc_b, ScaleOut::One);
          wg_commit(); fence_regs(D7);
        }
        #undef EMIT_SX8_CP
        wg_wait<0>();
        if constexpr (!PRELOAD_ALL_B) {
          if (kt + 1 < K_TILES) { cp_async_wait<0>(); __syncthreads(); }
        }
      }
    }

    u64 vals[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      u32 s0, s1, s2, s3, s4, s5, s6, s7;
      if constexpr (LVLS == 3) {
        s0 = D0[r]; s1 = D0[8 + r] + D1[r]; s2 = D0[16 + r] + D1[8 + r] + D2[r];
        s3 = D1[16 + r] + D2[8 + r] + D3[r]; s4 = D2[16 + r] + D3[8 + r] + D4[r];
        s5 = D3[16 + r] + D4[8 + r] + D5[r]; s6 = D4[16 + r] + D5[8 + r] + D6[r];
        s7 = D5[16 + r] + D6[8 + r] + D7[r];
      } else {
        s0 = D0[r]; s1 = D0[8 + r] + D1[r]; s2 = D1[8 + r] + D2[r]; s3 = D2[8 + r] + D3[r];
        s4 = D3[8 + r] + D4[r]; s5 = D4[8 + r] + D5[r]; s6 = D5[8 + r] + D6[r]; s7 = D6[8 + r] + D7[r];
      }
      vals[r] = horner_s32_to_u64(s0, s1, s2, s3, s4, s5, s6, s7);
    }

    const bool vec_out = out_is_vec128_nhwc(out);
    #pragma unroll
    for (int cv = 0; cv < 4; ++cv) {
      const int r0 = cv << 1;
      int row, col0;
      clayout_coord(tid, r0, row, col0);
      const int oh = oh0 + (row >> 3);
      const int ow = ow0 + (row & 7);
      const int64_t out_pix = static_cast<int64_t>(b) * out.sN
                            + static_cast<int64_t>(oh) * out.sH
                            + static_cast<int64_t>(ow) * out.sW;
      store_pair_co_pub(out, out_pix, b, d.n, co0 + col0, d.CO,
                        vals[r0], vals[r0 + 1], (oh < d.OH && ow < d.OW), vec_out, bias);
    }
  }
}

// Host functions

size_t conv_ss_packed_w_bytes(int CO, int CI, int FH, int FW) {
  const int co_tile = 16;
  const int K = CI * FH * FW;
  const int K_tiles = (K + 31) >> 5;
  const int CO_tiles = (CO + co_tile - 1) / co_tile;
  return static_cast<size_t>(CO_tiles) * K_tiles * 8 * (2 * co_tile) * 32;
}

void launch_conv_prep_w_ss_u8(
    Filter4DView w, int CO, int CI, int FH, int FW,
    uint8_t* w_packed, uint64_t seed_r, const int64_t* sd, int64_t sbase,
    cudaStream_t stream,
    bool flip_hw) {
  const int co_tile = 16;
  const int K = CI * FH * FW;
  const int K_tiles = (K + 31) >> 5;
  const int CO_tiles = (CO + co_tile - 1) / co_tile;
  const int total_g = (CO_tiles * co_tile) * (K_tiles << 2);
  const int blocks = (total_g + 127) / 128;

  MASKEDML_MASK_DISPATCH((
      conv_prep_w_ss_u8_kernel<RNGSEL, 16><<<blocks, 128,
          mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
          w, CO, CI, FH, FW, w_packed, seed_r, sd, sbase, flip_hw)));
}

template <class RNG>
static void dispatch_conv_ss_tc_typed(
    Tensor4DView x, const u8* w_packed, Tensor4DMutView out,
    const Conv2DDesc& d, u64 seed_s, const int64_t* sd, int64_t sbase,
    int log2_div, u64 seed_ts,
    cudaStream_t stream) {
  const bool is_3x3s1p1 = (d.FH == 3 && d.FW == 3
                           && d.sh == 1 && d.sw == 1
                           && d.ph == 1 && d.pw == 1
                           && d.OH == d.H && d.OW == d.W);
  const int CO_tiles = (d.CO + 15) >> 4;
  const bool use_ci3_fast = (mask_smem<RNG>::words == 0) && (d.CI == 3);
  constexpr int TS_EXTRA = 8192;
  if (is_3x3s1p1 && (use_ci3_fast || d.CI == 16 || d.CI == 32 || d.CI == 64)) {
    const int tw = (d.OW + 7) >> 3;
    const int th = (d.OH + 7) >> 3;
    dim3 grid(CO_tiles, th * tw, d.n);
    if constexpr (mask_smem<RNG>::words == 0) {
      if (d.CI == 3) {
        const int smem = total_dyn_smem_bytes<RNG>(35328 + TS_EXTRA);
        ensure_dyn_smem(conv3x3_ss_tc_wgmma_kernel<RNG, 3, true, 1, true>, smem);
        conv3x3_ss_tc_wgmma_kernel<RNG, 3, true, 1, true><<<grid, 128, smem, stream>>>(
            x, w_packed, out, d, seed_s, sd, sbase, log2_div, seed_ts);
        return;
      }
    }
    const int sX8_bytes = (d.CI == 16) ? (100 * 128) : (100 * 256);
    const int smem = total_dyn_smem_bytes<RNG>(16384 + sX8_bytes + 8192 + TS_EXTRA);
    if (d.CI == 16) {
      ensure_dyn_smem(conv3x3_ss_tc_wgmma_kernel<RNG, 16, true, 1, true>, smem);
      conv3x3_ss_tc_wgmma_kernel<RNG, 16, true, 1, true><<<grid, 128, smem, stream>>>(
          x, w_packed, out, d, seed_s, sd, sbase, log2_div, seed_ts);
    } else if (d.CI == 32) {
      ensure_dyn_smem(conv3x3_ss_tc_wgmma_kernel<RNG, 32, true, 1, true>, smem);
      conv3x3_ss_tc_wgmma_kernel<RNG, 32, true, 1, true><<<grid, 128, smem, stream>>>(
          x, w_packed, out, d, seed_s, sd, sbase, log2_div, seed_ts);
    } else {
      ensure_dyn_smem(conv3x3_ss_tc_wgmma_kernel<RNG, 64, true, 1, true>, smem);
      conv3x3_ss_tc_wgmma_kernel<RNG, 64, true, 1, true><<<grid, 128, smem, stream>>>(
          x, w_packed, out, d, seed_s, sd, sbase, log2_div, seed_ts);
    }
  } else {
    const int M_tiles = (d.n * d.OH * d.OW + 63) >> 6;
    dim3 grid(CO_tiles, M_tiles, 1);
    const int smem = total_dyn_smem_bytes<RNG>(16384 + 8192 + TS_EXTRA);
    ensure_dyn_smem(conv_im2col_ss_tc_wgmma_kernel<RNG, true, 1, true>, smem);
    conv_im2col_ss_tc_wgmma_kernel<RNG, true, 1, true><<<grid, 128, smem, stream>>>(
        x, w_packed, out, d, seed_s, sd, sbase, log2_div, seed_ts);
  }
}

void launch_conv_ss_tc_wgmma(
    Tensor4DView x, Filter4DView w, Tensor4DMutView out,
    const Conv2DDesc& d, uint8_t* w_packed_ws,
    uint64_t seed_r, uint64_t seed_s,
    const int64_t* sd, int64_t sbase,
    cudaStream_t stream, bool flip_hw, int log2_div, uint64_t seed_ts) {
  launch_conv_prep_w_ss_u8(w, d.CO, d.CI, d.FH, d.FW, w_packed_ws, seed_r, sd, sbase, stream, flip_hw);
  MASKEDML_MASK_DISPATCH(
      dispatch_conv_ss_tc_typed<RNGSEL>(x, w_packed_ws, out, d, seed_s, sd, sbase, log2_div, seed_ts, stream));
}

size_t conv_pub_packed_w_bytes(int CO, int CI, int FH, int FW, int lvls) {
  const int co_tile = 16;
  const int K = CI * FH * FW;
  const int K_tiles = (K + 31) >> 5;
  const int CO_tiles = (CO + co_tile - 1) / co_tile;
  return static_cast<size_t>(CO_tiles) * K_tiles * co_tile * lvls * 32;
}

void launch_conv_prep_w_pub_s8(
    Filter4DView w, int CO, int CI, int FH, int FW,
    int lvls,
    int8_t* w_packed, cudaStream_t stream) {
  const int co_tile = 16;
  const int K = CI * FH * FW;
  const int K_tiles = (K + 31) >> 5;
  const int CO_tiles = (CO + co_tile - 1) / co_tile;
  const int total = (CO_tiles * co_tile) * (K_tiles * 32);
  const int blocks = (total + 255) / 256;

  if (lvls == 2) {
    conv_prep_w_pub_s8_kernel<2, 1><<<blocks, 256, 0, stream>>>(w, CO, CI, FH, FW, w_packed);
  } else {
    conv_prep_w_pub_s8_kernel<3, 1><<<blocks, 256, 0, stream>>>(w, CO, CI, FH, FW, w_packed);
  }
}

template <int LVLS>
static void dispatch_conv_pub_mwg_typed(
    Tensor4DView x, const s8* w_packed,
    Tensor4DMutView out, const Conv2DDesc& d,
    cudaStream_t stream) {
  const int th = (d.OH + 7) >> 3;
  const int tw = (d.OW + 7) >> 3;
  dim3 grid((d.CO + 15) >> 4, th * tw, 2 * d.n);
  const int K_tiles = (d.CI * 9 + 31) / 32;
  const int smem = 256 + K_tiles * (16 * LVLS * 32) + d.CI * 800 + 3 * 8192;
  if (d.CI == 16) {
    ensure_dyn_smem(conv3x3_pub_sX8_wgmma_kernel<16, LVLS, true, 4>, smem);
    conv3x3_pub_sX8_wgmma_kernel<16, LVLS, true, 4><<<grid, 512, smem, stream>>>(x, w_packed, out, d, nullptr);
  } else if (d.CI == 32) {
    ensure_dyn_smem(conv3x3_pub_sX8_wgmma_kernel<32, LVLS, true, 4>, smem);
    conv3x3_pub_sX8_wgmma_kernel<32, LVLS, true, 4><<<grid, 512, smem, stream>>>(x, w_packed, out, d, nullptr);
  } else {
    ensure_dyn_smem(conv3x3_pub_sX8_wgmma_kernel<64, LVLS, true, 4>, smem);
    conv3x3_pub_sX8_wgmma_kernel<64, LVLS, true, 4><<<grid, 512, smem, stream>>>(x, w_packed, out, d, nullptr);
  }
}

template <int LVLS, int SPLIT_K_MODE>
static void dispatch_conv_pub_raw_typed(
    Tensor4DView x, const s8* w_packed,
    Tensor4DMutView out, const Conv2DDesc& d, int split_k, cudaStream_t stream, bool force_im2col) {
  const bool is_3x3s1p1 = (!force_im2col && split_k == 1
                           && d.FH == 3 && d.FW == 3
                           && d.sh == 1 && d.sw == 1
                           && d.ph == 1 && d.pw == 1
                           && d.OH == d.H && d.OW == d.W);
  if (is_3x3s1p1 && d.CI == 3) {
    const int th = (d.OH + 7) >> 3;
    const int tw = (d.OW + 7) >> 3;
    dim3 grid((d.CO + 15) >> 4, th * tw, 2 * d.n);
    constexpr int bpad = ((16 * LVLS * 32) + 255) & ~255;
    const int smem = 256 + bpad + 16384 + 2400;
    conv3x3_pub_ci3_colpack16_kernel<LVLS><<<grid, 128, smem, stream>>>(x, w_packed, out, d, nullptr);
    return;
  }
  if (is_3x3s1p1 && (d.CI == 16 || d.CI == 32 || d.CI == 64)) {
    const int th = (d.OH + 7) >> 3;
    const int tw = (d.OW + 7) >> 3;
    const int CO_tiles = (d.CO + 15) >> 4;
    if ((d.CI == 32 || d.CI == 64) && (2 * d.n * th * tw * CO_tiles <= 32)) {
      dispatch_conv_pub_mwg_typed<LVLS>(x, w_packed, out, d, stream);
      return;
    }
    dim3 grid(CO_tiles, th * tw, 2 * d.n);
    constexpr int btile = 16 * LVLS * 32;
    constexpr int bpad  = (btile + 255) & ~255;
    const int K_tiles = (d.CI * 9 + 31) / 32;
    const int b_area = (d.CI == 16 || d.CI == 32) ? (K_tiles * btile) : (2 * bpad);
    const int smem = 256 + b_area + d.CI * 800;
    if (d.CI == 16) {
      ensure_dyn_smem(conv3x3_pub_sX8_wgmma_kernel<16, LVLS, true, 1>, smem);
      conv3x3_pub_sX8_wgmma_kernel<16, LVLS, true, 1><<<grid, 128, smem, stream>>>(x, w_packed, out, d, nullptr);
    } else if (d.CI == 32) {
      ensure_dyn_smem(conv3x3_pub_sX8_wgmma_kernel<32, LVLS, true, 1>, smem);
      conv3x3_pub_sX8_wgmma_kernel<32, LVLS, true, 1><<<grid, 128, smem, stream>>>(x, w_packed, out, d, nullptr);
    } else {
      ensure_dyn_smem(conv3x3_pub_sX8_wgmma_kernel<64, LVLS, true, 1>, smem);
      conv3x3_pub_sX8_wgmma_kernel<64, LVLS, true, 1><<<grid, 128, smem, stream>>>(x, w_packed, out, d, nullptr);
    }
    return;
  }

  const int M_tiles = (2 * d.n * d.OH * d.OW + 63) >> 6;
  const int K_tiles = (d.CI * d.FH * d.FW + 31) >> 5;
  const int kt_per_sk = (K_tiles + split_k - 1) / split_k;
  const int active_sk = (K_tiles + kt_per_sk - 1) / kt_per_sk;
  dim3 grid((d.CO + 15) >> 4, M_tiles, active_sk);
  const int sA_bytes = (kt_per_sk == 1) ? 0 : 16384;
  const int smem = total_dyn_smem_bytes<NoDrawStream>(2 * (((16 * LVLS * 32) + 255) & ~255) + sA_bytes);
  conv_pub_colpack16_wgmma_kernel<NoDrawStream, LVLS, false, SPLIT_K_MODE><<<grid, 128, smem, stream>>>(
      x, w_packed, out, nullptr, d, 0, split_k, 0ULL, nullptr, 0, nullptr);
}

template <class RNG, int LVLS>
static void dispatch_conv_pub_ts_typed(
    Tensor4DView x, const s8* w_packed,
    Tensor4DMutView out, const Conv2DDesc& d, int log2_div,
    u64 seed_ts, const int64_t* sd, int64_t sbase, cudaStream_t stream) {
  const int P_tiles = (d.n * d.OH * d.OW + 31) >> 5;
  const int K_tiles = (d.CI * d.FH * d.FW + 31) >> 5;
  const int sA_bytes = (K_tiles == 1) ? 0 : 16384;
  dim3 grid((d.CO + 15) >> 4, P_tiles, 1);
  const int smem = total_dyn_smem_bytes<RNG>(2 * (((16 * LVLS * 32) + 255) & ~255) + sA_bytes);
  conv_pub_colpack16_wgmma_kernel<RNG, LVLS, true, 0, true><<<grid, 128, smem, stream>>>(
      x, w_packed, out, nullptr, d, log2_div, 1, seed_ts, sd, sbase, nullptr);
}

void launch_conv_pub_tc_wgmma(
    Tensor4DView x, const int8_t* w_packed, int lvls,
    Tensor4DMutView out, const Conv2DDesc& d,
    int log2_div, int split_k, uint64_t seed_ts, const int64_t* sd, int64_t sbase,
    cudaStream_t stream) {
  if (log2_div > 0) {      // one word per truncation
    if (lvls == 2) {
      MASKEDML_MASK_DISPATCH((dispatch_conv_pub_ts_typed<RNGSEL, 2>(x, w_packed, out, d, log2_div, seed_ts, sd, sbase, stream)));
    } else {
      MASKEDML_MASK_DISPATCH((dispatch_conv_pub_ts_typed<RNGSEL, 3>(x, w_packed, out, d, log2_div, seed_ts, sd, sbase, stream)));
    }
    return;
  }

  const int K_tiles = (d.CI * d.FH * d.FW + 31) >> 5;
  if (split_k < 1) split_k = 1;
  if (split_k > K_tiles) split_k = K_tiles;
  const int kt_per_sk = (K_tiles + split_k - 1) / split_k;
  const int active_sk = (K_tiles + kt_per_sk - 1) / kt_per_sk;

  if (active_sk == 1) {
    if (lvls == 2) dispatch_conv_pub_raw_typed<2, 0>(x, w_packed, out, d, 1, stream, false);
    else           dispatch_conv_pub_raw_typed<3, 0>(x, w_packed, out, d, 1, stream, false);
  } else {
    const bool use_mwg_3x3 = (d.FH == 3 && d.FW == 3
                              && d.sh == 1 && d.sw == 1
                              && d.ph == 1 && d.pw == 1
                              && d.OH == d.H && d.OW == d.W
                              && (d.CI == 16 || d.CI == 32 || d.CI == 64));
    if (use_mwg_3x3) {
      if (lvls == 2) dispatch_conv_pub_mwg_typed<2>(x, w_packed, out, d, stream);
      else           dispatch_conv_pub_mwg_typed<3>(x, w_packed, out, d, stream);
    } else {
      const int64_t out_elems = static_cast<int64_t>(2 * d.n) * d.OH * d.OW * d.CO;
      cudaMemsetAsync(out.ptr, 0, static_cast<size_t>(out_elems) * sizeof(int64_t), stream);
      if (lvls == 2) dispatch_conv_pub_raw_typed<2, 1>(x, w_packed, out, d, split_k, stream, true);
      else           dispatch_conv_pub_raw_typed<3, 1>(x, w_packed, out, d, split_k, stream, true);
    }
  }
}

}  // namespace nonllm_tc
