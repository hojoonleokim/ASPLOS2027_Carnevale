// Weight gradients of the convolutions on Tensor Cores (H100)
#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>
#include <type_traits>

#include "nonllm_tc_common.cuh"
#include "wgrad_tc_api.cuh"
#include "trunc_ts.cuh"
#include "aes_root.cuh"
#include "mask_stream.cuh"

namespace nonllm_tc {
// Division by a constant, loads, and packing of bytes
struct FastDivMod {
  uint32_t d;
  uint32_t mul;
  uint32_t sh1;
  uint32_t sh2;

  __host__ static FastDivMod make(uint32_t d_) {
    FastDivMod f;
    f.d = d_;
    if (d_ <= 1u) {
      f.mul = 0u;
      f.sh1 = 0u;
      f.sh2 = 0u;
    } else if ((d_ & (d_ - 1u)) == 0u) {
      f.mul = 0u;
      f.sh1 = 1u;
      uint32_t l = 0u;
      while ((1u << l) < d_) ++l;
      f.sh2 = l - 1u;
    } else {
      uint32_t l = 0u;
      while ((1u << l) < d_) ++l;
      uint64_t m = ((1ULL << (32u + l)) + d_ - 1u) / d_ - (1ULL << 32u);
      f.mul = static_cast<uint32_t>(m);
      f.sh1 = 1u;
      f.sh2 = l - 1u;
    }
    return f;
  }

  __device__ __forceinline__ void divmod(uint32_t x, uint32_t& q, uint32_t& r) const {
    uint32_t t = __umulhi(x, mul);
    q = (t + ((x - t) >> sh1)) >> sh2;
    r = x - q * d;
  }
};

__device__ __forceinline__ u64 ldg_u64_pred(const int64_t* ptr, bool pred) {
  u64 val = 0ULL;
  asm volatile(
      "{\n"
      "  .reg .pred p;\n"
      "  setp.ne.b32 p, %2, 0;\n"
      "  @p ld.global.nc.u64 %0, [%1];\n"
      "}\n"
      : "+l"(val) : "l"(ptr), "r"(int(pred)));
  return val;
}

// Limbs of four 32-bit words, one per lane
__device__ __forceinline__ u32 transpose_4x4_bytes(u32 x, int lane) {
  u32 t1 = __shfl_xor_sync(0xFFFFFFFFu, x, 1);
  u32 a = (lane & 1) ? __byte_perm(t1, x, 0x7351u) : __byte_perm(x, t1, 0x6240u);
  u32 t2 = __shfl_xor_sync(0xFFFFFFFFu, a, 2);
  return (lane & 2) ? __byte_perm(t2, a, 0x7632u) : __byte_perm(a, t2, 0x5410u);
}

__device__ __forceinline__ void pack_4u32_to_rA_half(
    u32 w0, u32 w1, u32 w2, u32 w3, u32 (&rA)[8][4], int base_limb, int slot) {
  const u32 p01_e = __byte_perm(w0, w1, 0x6240u);
  const u32 p23_e = __byte_perm(w2, w3, 0x6240u);
  rA[base_limb + 0][slot] = __byte_perm(p01_e, p23_e, 0x5410u);
  rA[base_limb + 2][slot] = __byte_perm(p01_e, p23_e, 0x7632u);

  const u32 p01_o = __byte_perm(w0, w1, 0x7351u);
  const u32 p23_o = __byte_perm(w2, w3, 0x7351u);
  rA[base_limb + 1][slot] = __byte_perm(p01_o, p23_o, 0x5410u);
  rA[base_limb + 3][slot] = __byte_perm(p01_o, p23_o, 0x7632u);
}

static constexpr int RHS_SMEM_BRICK_STRIDE = 1056;

template <class RNG>
struct wgrad_run_on {
  static constexpr bool value = !mask_philox_stream<RNG>::value && !mask_group_gain<RNG, 8>::value && !mask_is_hwfifo<RNG>::value;
};

struct RhsC16SmemG { u64 g[2][2][32][17]; };

template <class RNG, bool NHWC_FAST>
__global__ void __launch_bounds__(128) wgrad_rhs_u8_c16_kernel(
    const int64_t* __restrict__ g, u64 seed_r, uint8_t* __restrict__ rhs_u8,
    int n, long long K, long long K_tiles,
    FastDivMod div_L, FastDivMod div_OW,
    long long gsn, long long gsc, long long gsh, long long gsw,
    const int64_t* __restrict__ sd, long long sbase) {
  MaskBlock<RNG> mblk;
  if (sd) seed_r = static_cast<u64>(sd[sbase + 0]);

  __shared__ alignas(16) u8 sB[2][8][RHS_SMEM_BRICK_STRIDE];
  __shared__ alignas(16) RhsC16SmemG sG;

  const int tid = threadIdx.x;
  const int sub = tid >> 6;
  const int sub_tid = tid & 63;
  const int co_grp = (sub_tid >> 5) << 3;
  const int kk = sub_tid & 31;
  const int p = kk & 3;
  const int k4 = kk & ~3;

  const long long kt_pair = static_cast<long long>(blockIdx.x);
  const long long kt = kt_pair * 2 + sub;
  const long long k = kt * 32 + kk;
  const bool kin = (k < K);

  #pragma unroll
  for (int step = 0; step < 4; ++step) {
    const int idx16 = tid + step * 128;
    const int sub_l = idx16 >> 8;
    const int kk_l = (idx16 >> 3) & 31;
    const int cp = idx16 & 7;
    const long long k_g = (kt_pair * 2 + sub_l) * 32 + kk_l;
    if (k_g < K) {
      const ulonglong2 d0 = reinterpret_cast<const ulonglong2*>(g + k_g * 16LL)[cp];
      const ulonglong2 d1 = reinterpret_cast<const ulonglong2*>(g + (K + k_g) * 16LL)[cp];
      sG.g[sub_l][0][kk_l][cp * 2 + 0] = d0.x;
      sG.g[sub_l][0][kk_l][cp * 2 + 1] = d0.y;
      sG.g[sub_l][1][kk_l][cp * 2 + 0] = d1.x;
      sG.g[sub_l][1][kk_l][cp * 2 + 1] = d1.y;
    }
  }
  __syncthreads();

  using GroupRNG = typename std::conditional<mask_philox_stream<RNG>::value,
      maskedml_philox::PhiloxStreamG<2, true>, mask_group_t<RNG, 8>>::type;
  const auto mblk_g = mask_group_blk<GroupRNG, RNG>::get(mblk);
  const u64 e0 = static_cast<u64>(k) * 16ULL + static_cast<u64>(co_grp);
  GroupRNG st;
  mask_init_aligned(&st, mblk_g, seed_r, e0);

  auto emit_co = [&](int t, u64 rr) {
    const int co = co_grp + t;
    u64 y0 = 0ULL, y1 = 0ULL;
    if (kin) {
      u64 v0, v1;
      v0 = sG.g[sub][0][kk][co];
      v1 = sG.g[sub][1][kk][co];
      y0 = opaque_add_u64(v0, rr);
      y1 = opaque_sub_u64(v1, rr);
    }

    const u32 y0_lo = transpose_4x4_bytes(static_cast<u32>(y0), kk);
    const u32 y0_hi = transpose_4x4_bytes(static_cast<u32>(y0 >> 32), kk);
    const int off0 = swiz32_byte_off(co, k4);
    *reinterpret_cast<u32*>(&sB[sub][p][off0])     = y0_lo;
    *reinterpret_cast<u32*>(&sB[sub][4 + p][off0]) = y0_hi;

    const u32 y1_lo = transpose_4x4_bytes(static_cast<u32>(y1), kk);
    const u32 y1_hi = transpose_4x4_bytes(static_cast<u32>(y1 >> 32), kk);
    const int off1 = swiz32_byte_off(16 + co, k4);
    *reinterpret_cast<u32*>(&sB[sub][p][off1])     = y1_lo;
    *reinterpret_cast<u32*>(&sB[sub][4 + p][off1]) = y1_hi;
  };

  if (kt < K_tiles) {
#ifdef MASKEDML_ENABLE_HW_LOWERING
    if constexpr (std::is_same<RNG, HwFifoStream>::value) {
      #pragma unroll
      for (int t = 0; t < 8; t += 2) {
        unsigned int w0, w1, w2, w3;
        hwfifo_pop4(&st, w0, w1, w2, w3);
        emit_co(t,     (static_cast<u64>(w0) << 32) | static_cast<u64>(w1));
        emit_co(t + 1, (static_cast<u64>(w2) << 32) | static_cast<u64>(w3));
      }
    } else
#endif
    {
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
        const u64 rr = random_u64(&st);
#ifdef MASKEDML_ENABLE_HWFIFO
        if constexpr (!std::is_same<RNG, HwFifoStream>::value) {
          if (!wgrad_run_on<RNG>::value && t < 7) mask_next_index(&st, mblk_g, seed_r, e0 + static_cast<u64>(t + 1));
        }
#else
        if (!wgrad_run_on<RNG>::value && t < 7) mask_next_index(&st, mblk_g, seed_r, e0 + static_cast<u64>(t + 1));
#endif
        emit_co(t, rr);
      }
    }
  }
  __syncthreads();

  #pragma unroll
  for (int s_idx = 0; s_idx < 2; ++s_idx) {
    const long long kt_out = kt_pair * 2 + s_idx;
    if (kt_out < K_tiles) {
      uint4* dst = reinterpret_cast<uint4*>(rhs_u8 + kt_out * 8192LL);
      #pragma unroll
      for (int step = 0; step < 4; ++step) {
        const int idx16 = tid + step * 128;
        const int limb = idx16 >> 6;
        const int off16 = idx16 & 63;
        dst[idx16] = reinterpret_cast<const uint4*>(&sB[s_idx][limb][0])[off16];
      }
    }
  }
}

struct RhsC32SmemG { u64 g[2][32][33]; };

template <class RNG, bool NHWC_FAST>
__global__ void __launch_bounds__(128) wgrad_rhs_u8_c32_kernel(
    const int64_t* __restrict__ g, u64 seed_r, uint8_t* __restrict__ rhs_u8,
    int n, int Cout, long long K, int N_tiles_32,
    FastDivMod div_L, FastDivMod div_OW,
    long long gsn, long long gsc, long long gsh, long long gsw,
    const int64_t* __restrict__ sd, long long sbase) {
  MaskBlock<RNG> mblk;
  if (sd) seed_r = static_cast<u64>(sd[sbase + 0]);

  __shared__ alignas(16) u8 sB0[8][RHS_SMEM_BRICK_STRIDE];
  __shared__ alignas(16) u8 sB1[8][RHS_SMEM_BRICK_STRIDE];
  __shared__ alignas(16) RhsC32SmemG sG;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int kk = tid & 31;
  const int p = kk & 3;
  const int k4 = kk & ~3;

  const long long kt = static_cast<long long>(blockIdx.x);
  const int co_tile = static_cast<int>(blockIdx.y);
  const int co_base = co_tile * 32 + warp * 8;
  const long long k = kt * 32 + kk;
  const bool kin = (k < K);

  const long long share_stride = K * static_cast<long long>(Cout);
  const long long col_off = static_cast<long long>(co_tile * 32);
  #pragma unroll
  for (int step = 0; step < 4; ++step) {
    const int idx16 = tid + step * 128;
    const int kk_l = idx16 >> 4;
    const int cp = idx16 & 15;
    const long long k_g = kt * 32 + kk_l;
    if (k_g < K) {
      const long long row_off = k_g * static_cast<long long>(Cout) + col_off;
      const ulonglong2 d0 = reinterpret_cast<const ulonglong2*>(g + row_off)[cp];
      const ulonglong2 d1 = reinterpret_cast<const ulonglong2*>(g + share_stride + row_off)[cp];
      sG.g[0][kk_l][cp * 2 + 0] = d0.x;
      sG.g[0][kk_l][cp * 2 + 1] = d0.y;
      sG.g[1][kk_l][cp * 2 + 0] = d1.x;
      sG.g[1][kk_l][cp * 2 + 1] = d1.y;
    }
  }
  __syncthreads();

  using GroupRNG = typename std::conditional<mask_philox_stream<RNG>::value,
      maskedml_philox::PhiloxStreamG<2, true>, mask_group_t<RNG, 8>>::type;
  const auto mblk_g = mask_group_blk<GroupRNG, RNG>::get(mblk);
  const u64 e0 = static_cast<u64>(k) * static_cast<u64>(Cout) + static_cast<u64>(co_base);
  GroupRNG st;
  mask_init_aligned(&st, mblk_g, seed_r, e0);

  auto emit_co = [&](int t, u64 rr) {
    const int nr = warp * 8 + t;
    u64 y0 = 0ULL, y1 = 0ULL;
    if (kin) {
      u64 v0, v1;
      v0 = sG.g[0][kk][nr];
      v1 = sG.g[1][kk][nr];
      y0 = opaque_add_u64(v0, rr);
      y1 = opaque_sub_u64(v1, rr);
    }

    const int off = swiz32_byte_off(nr, k4);
    const u32 y0_lo = transpose_4x4_bytes(static_cast<u32>(y0), kk);
    const u32 y0_hi = transpose_4x4_bytes(static_cast<u32>(y0 >> 32), kk);
    *reinterpret_cast<u32*>(&sB0[p][off])     = y0_lo;
    *reinterpret_cast<u32*>(&sB0[4 + p][off]) = y0_hi;

    const u32 y1_lo = transpose_4x4_bytes(static_cast<u32>(y1), kk);
    const u32 y1_hi = transpose_4x4_bytes(static_cast<u32>(y1 >> 32), kk);
    *reinterpret_cast<u32*>(&sB1[p][off])     = y1_lo;
    *reinterpret_cast<u32*>(&sB1[4 + p][off]) = y1_hi;
  };

#ifdef MASKEDML_ENABLE_HW_LOWERING
  if constexpr (std::is_same<RNG, HwFifoStream>::value) {
    #pragma unroll
    for (int t = 0; t < 8; t += 2) {
      unsigned int w0, w1, w2, w3;
      hwfifo_pop4(&st, w0, w1, w2, w3);
      emit_co(t,     (static_cast<u64>(w0) << 32) | static_cast<u64>(w1));
      emit_co(t + 1, (static_cast<u64>(w2) << 32) | static_cast<u64>(w3));
    }
  } else
#endif
  {
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      const u64 rr = random_u64(&st);
#ifdef MASKEDML_ENABLE_HWFIFO
      if constexpr (!std::is_same<RNG, HwFifoStream>::value) {
        if (!wgrad_run_on<RNG>::value && t < 7) mask_next_index(&st, mblk_g, seed_r, e0 + static_cast<u64>(t + 1));
      }
#else
      if (!wgrad_run_on<RNG>::value && t < 7) mask_next_index(&st, mblk_g, seed_r, e0 + static_cast<u64>(t + 1));
#endif
      emit_co(t, rr);
    }
  }
  __syncthreads();

  const int nt32_0 = co_tile;
  const int nt32_1 = (Cout >> 5) + co_tile;
  uint4* dst0 = reinterpret_cast<uint4*>(rhs_u8 + (kt * N_tiles_32 + nt32_0) * 8192LL);
  uint4* dst1 = reinterpret_cast<uint4*>(rhs_u8 + (kt * N_tiles_32 + nt32_1) * 8192LL);
  #pragma unroll
  for (int step = 0; step < 4; ++step) {
    const int idx16 = tid + step * 128;
    const int limb = idx16 >> 6;
    const int off16 = idx16 & 63;
    dst0[idx16] = reinterpret_cast<const uint4*>(&sB0[limb][0])[off16];
    dst1[idx16] = reinterpret_cast<const uint4*>(&sB1[limb][0])[off16];
  }
}

void wgrad_rhs_u8_launch(
    const int64_t* g, unsigned long long seed_r, uint8_t* rhs_u8,
    int n, int Cout, long long L,
    long long gsn, long long gsc, long long gsh, long long gsw, int OW,
    const int64_t* sd, long long sbase, cudaStream_t stream) {
  const long long K = static_cast<long long>(n) * L;
  const long long K_tiles = (K + 31) / 32;
  const int N_tiles_32 = (2 * Cout + 31) / 32;
  const FastDivMod div_L = FastDivMod::make(static_cast<uint32_t>(L));
  const FastDivMod div_OW = FastDivMod::make(static_cast<uint32_t>(OW));

  if (Cout == 16) {
    const unsigned grid_x = static_cast<unsigned>((K_tiles + 1) / 2);
    MASKEDML_MASK_DISPATCH((
      wgrad_rhs_u8_c16_kernel<RNGSEL, true><<<grid_x, 128,
          mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
          g, seed_r, rhs_u8, n, K, K_tiles, div_L, div_OW,
          gsn, gsc, gsh, gsw, sd, sbase)));
  } else {
    dim3 grid(static_cast<unsigned>(K_tiles), static_cast<unsigned>(Cout / 32));
    MASKEDML_MASK_DISPATCH((
      wgrad_rhs_u8_c32_kernel<RNGSEL, true><<<grid, 128,
          mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
          g, seed_r, rhs_u8, n, Cout, K, N_tiles_32, div_L, div_OW,
          gsn, gsc, gsh, gsw, sd, sbase)));
  }
}

// Elements of the image for each row of the product
struct RowMeta {
  const int64_t* ptr;
  int kh_m_ph;
  int kw_m_pw;
};

__device__ __forceinline__ RowMeta make_row_meta(
    const int64_t* x, int row, int M, int M2, int n, int KH, int KW, int ph, int pw,
    long long xsn, long long xsc, long long xsh, long long xsw) {
  RowMeta rm;
  if (row < M2) {
    const int s = (row >= M) ? 1 : 0;
    const int mm = row - s * M;
    const int k_area = KH * KW;
    const int ci = mm / k_area;
    const int rem = mm - ci * k_area;
    const int kh = rem / KW;
    const int kw = rem - kh * KW;
    rm.kh_m_ph = kh - ph;
    rm.kw_m_pw = kw - pw;
    rm.ptr = x + static_cast<long long>(s * n) * xsn +
             static_cast<long long>(ci) * xsc +
             static_cast<long long>(rm.kh_m_ph) * xsh +
             static_cast<long long>(rm.kw_m_pw) * xsw;
  } else {
    rm.ptr = x;
    rm.kh_m_ph = -1000000000;
    rm.kw_m_pw = -1000000000;
  }
  return rm;
}

__device__ __forceinline__ void load_a_direct_16(
    u64 (&v0)[4], u64 (&v1)[4], u64 (&v2)[4], u64 (&v3)[4],
    const RowMeta& rm0, const RowMeta& rm1,
    long long kt, long long k_end, int t4,
    const FastDivMod& div_L, const FastDivMod& div_OW,
    int H, int W, int sh, int sw,
    long long xsn, long long xsh, long long xsw, long long step_w) {
  const long long k_base0 = (kt << 5) + (t4 << 2);
  const long long k_base1 = k_base0 + 16;

  const int rem0 = (k_base0 + 4 <= k_end) ? 4 : ((k_base0 < k_end) ? static_cast<int>(k_end - k_base0) : 0);
  uint32_t i0 = 0, l0 = 0, oh0 = 0, ow0 = 0;
  if (rem0 > 0) {
    div_L.divmod(static_cast<uint32_t>(k_base0), i0, l0);
    div_OW.divmod(l0, oh0, ow0);
  }
  const int oh0_s = static_cast<int>(oh0) * sh;
  const int ow0_s = static_cast<int>(ow0) * sw;
  const long long koff0 = static_cast<long long>(i0) * xsn +
                          static_cast<long long>(oh0_s) * xsh +
                          static_cast<long long>(ow0_s) * xsw;
  const bool h0_ok0 = (rem0 > 0) && (static_cast<unsigned>(oh0_s + rm0.kh_m_ph) < static_cast<unsigned>(H));
  const bool h1_ok0 = (rem0 > 0) && (static_cast<unsigned>(oh0_s + rm1.kh_m_ph) < static_cast<unsigned>(H));
  const int64_t* p0_q0 = rm0.ptr + koff0;
  const int64_t* p1_q0 = rm1.ptr + koff0;
  const int ww0_q0 = ow0_s + rm0.kw_m_pw;
  const int ww1_q0 = ow0_s + rm1.kw_m_pw;

  const int rem1 = (k_base1 + 4 <= k_end) ? 4 : ((k_base1 < k_end) ? static_cast<int>(k_end - k_base1) : 0);
  uint32_t i1 = 0, l1 = 0, oh1 = 0, ow1 = 0;
  if (rem1 > 0) {
    div_L.divmod(static_cast<uint32_t>(k_base1), i1, l1);
    div_OW.divmod(l1, oh1, ow1);
  }
  const int oh1_s = static_cast<int>(oh1) * sh;
  const int ow1_s = static_cast<int>(ow1) * sw;
  const long long koff1 = static_cast<long long>(i1) * xsn +
                          static_cast<long long>(oh1_s) * xsh +
                          static_cast<long long>(ow1_s) * xsw;
  const bool h0_ok1 = (rem1 > 0) && (static_cast<unsigned>(oh1_s + rm0.kh_m_ph) < static_cast<unsigned>(H));
  const bool h1_ok1 = (rem1 > 0) && (static_cast<unsigned>(oh1_s + rm1.kh_m_ph) < static_cast<unsigned>(H));
  const int64_t* p0_q1 = rm0.ptr + koff1;
  const int64_t* p1_q1 = rm1.ptr + koff1;
  const int ww0_q1 = ow1_s + rm0.kw_m_pw;
  const int ww1_q1 = ow1_s + rm1.kw_m_pw;

  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const bool k0_ok = (q < rem0);
    const bool k1_ok = (q < rem1);
    v0[q] = ldg_u64_pred(p0_q0 + q * step_w, h0_ok0 && k0_ok && (static_cast<unsigned>(ww0_q0 + q * sw) < static_cast<unsigned>(W)));
    v1[q] = ldg_u64_pred(p1_q0 + q * step_w, h1_ok0 && k0_ok && (static_cast<unsigned>(ww1_q0 + q * sw) < static_cast<unsigned>(W)));
    v2[q] = ldg_u64_pred(p0_q1 + q * step_w, h0_ok1 && k1_ok && (static_cast<unsigned>(ww0_q1 + q * sw) < static_cast<unsigned>(W)));
    v3[q] = ldg_u64_pred(p1_q1 + q * step_w, h1_ok1 && k1_ok && (static_cast<unsigned>(ww1_q1 + q * sw) < static_cast<unsigned>(W)));
  }
}

__device__ __forceinline__ void copy_b_stage_32(
    u8* sB_stage, const u8* __restrict__ rhs_u8,
    long long kt, int nt32, int N_tiles_32, int tid) {
  const u8* src = rhs_u8 + (kt * N_tiles_32 + nt32) * 8192LL + tid * 16;
  u8* dst = sB_stage + tid * 16;
  #pragma unroll
  for (int step = 0; step < 4; ++step) {
    cp_async_16b_uncond(dst + step * 2048, src + step * 2048);
  }
}

static constexpr int WGRAD_RS_STAGES = 4;
static constexpr int WGRAD_RS_SB_STAGE_BYTES = 8 * 1024;

template <bool OW_DIV4>
__global__ void __launch_bounds__(128, 2) wgrad_tc_wgmma_kernel(
    const int64_t* __restrict__ x,
    const uint8_t* __restrict__ rhs_u8,
    int64_t* __restrict__ products,
    int n, int Cin, int H, int W, int KH, int KW,
    int ph, int pw, int sh, int sw,
    int M, int M2, int Cout2, int N_tiles_32,
    long long K, long long kslice,
    FastDivMod div_L, FastDivMod div_OW,
    long long xsn, long long xsc, long long xsh, long long xsw) {
  __shared__ alignas(256) u8 sB_base[WGRAD_RS_STAGES * WGRAD_RS_SB_STAGE_BYTES];

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int t4   = lane & 3;

  const int m0   = static_cast<int>(blockIdx.x) * 64;
  const int nt32 = static_cast<int>(blockIdx.y);
  const int n0   = nt32 * 32;
  const int sp   = static_cast<int>(blockIdx.z);

  const long long k_start = static_cast<long long>(sp) * kslice;
  const long long k_end   = (k_start + kslice < K) ? (k_start + kslice) : K;
  const long long kt_start = k_start >> 5;
  const int n_tiles = (k_start < k_end) ? static_cast<int>((k_end - k_start + 31) >> 5) : 0;

  const int r0_global = m0 + (warp << 4) + g;
  const RowMeta rm0 = make_row_meta(x, r0_global,     M, M2, n, KH, KW, ph, pw, xsn, xsc, xsh, xsw);
  const RowMeta rm1 = make_row_meta(x, r0_global + 8, M, M2, n, KH, KW, ph, pw, xsn, xsc, xsh, xsw);
  const long long step_w = static_cast<long long>(sw) * xsw;

  u32 S[8][16];
  #pragma unroll
  for (int d = 0; d < 8; ++d) {
    #pragma unroll
    for (int r = 0; r < 16; ++r) S[d][r] = 0u;
    fence_regs(S[d]);
  }

  if (n_tiles > 0) {
    copy_b_stage_32(sB_base + 0 * WGRAD_RS_SB_STAGE_BYTES, rhs_u8, kt_start + 0, nt32, N_tiles_32, tid);
    cp_async_commit();
    if (1 < n_tiles) copy_b_stage_32(sB_base + 1 * WGRAD_RS_SB_STAGE_BYTES, rhs_u8, kt_start + 1, nt32, N_tiles_32, tid);
    cp_async_commit();
    if (2 < n_tiles) copy_b_stage_32(sB_base + 2 * WGRAD_RS_SB_STAGE_BYTES, rhs_u8, kt_start + 2, nt32, N_tiles_32, tid);
    cp_async_commit();

    u64 v0[4], v1[4], v2[4], v3[4];
    load_a_direct_16(v0, v1, v2, v3, rm0, rm1, kt_start + 0, k_end, t4,
                     div_L, div_OW, H, W, sh, sw, xsn, xsh, xsw, step_w);
    u32 rA[8][4];
    pack_4u32_to_rA_half(static_cast<u32>(v0[0]), static_cast<u32>(v0[1]),
                         static_cast<u32>(v0[2]), static_cast<u32>(v0[3]), rA, 0, 0);
    pack_4u32_to_rA_half(static_cast<u32>(v1[0]), static_cast<u32>(v1[1]),
                         static_cast<u32>(v1[2]), static_cast<u32>(v1[3]), rA, 0, 1);
    pack_4u32_to_rA_half(static_cast<u32>(v2[0]), static_cast<u32>(v2[1]),
                         static_cast<u32>(v2[2]), static_cast<u32>(v2[3]), rA, 0, 2);
    pack_4u32_to_rA_half(static_cast<u32>(v3[0]), static_cast<u32>(v3[1]),
                         static_cast<u32>(v3[2]), static_cast<u32>(v3[3]), rA, 0, 3);

    u32 hi0[4], hi1[4], hi2[4], hi3[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      hi0[q] = static_cast<u32>(v0[q] >> 32);
      hi1[q] = static_cast<u32>(v1[q] >> 32);
      hi2[q] = static_cast<u32>(v2[q] >> 32);
      hi3[q] = static_cast<u32>(v3[q] >> 32);
    }

    cp_async_wait<2>();
    __syncthreads();

    const uint64_t desc_b0 = make_desc_sw32(sB_base);
    int stage = 0;

    for (int t = 0; t < n_tiles; ++t) {
      const uint64_t desc_b_cur = desc_add_bytes(desc_b0, static_cast<u32>(stage * WGRAD_RS_SB_STAGE_BYTES));

      #pragma unroll
      for (int i = 0; i < 4; ++i) fence_rA(rA[i]);
      wg_arrive();
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 8 - i; ++j) {
          wgmma_64x32x32_u8u8_rs(
              S[i + j], rA[i],
              desc_add_bytes(desc_b_cur, static_cast<u32>(j * 1024)),
              ScaleOut::One);
        }
      }
      wg_commit();

      if (t > 0) wg_wait<1>();

      const int pref_stage = (stage + 3) & 3;
      if (t + 3 < n_tiles) {
        copy_b_stage_32(sB_base + pref_stage * WGRAD_RS_SB_STAGE_BYTES,
                        rhs_u8, kt_start + t + 3, nt32, N_tiles_32, tid);
      }
      cp_async_commit();

      pack_4u32_to_rA_half(hi0[0], hi0[1], hi0[2], hi0[3], rA, 4, 0);
      pack_4u32_to_rA_half(hi1[0], hi1[1], hi1[2], hi1[3], rA, 4, 1);
      pack_4u32_to_rA_half(hi2[0], hi2[1], hi2[2], hi2[3], rA, 4, 2);
      pack_4u32_to_rA_half(hi3[0], hi3[1], hi3[2], hi3[3], rA, 4, 3);

      #pragma unroll
      for (int i = 4; i < 8; ++i) fence_rA(rA[i]);
      wg_arrive();
      #pragma unroll
      for (int i = 4; i < 8; ++i) {
        #pragma unroll
        for (int j = 0; j < 8 - i; ++j) {
          wgmma_64x32x32_u8u8_rs(
              S[i + j], rA[i],
              desc_add_bytes(desc_b_cur, static_cast<u32>(j * 1024)),
              ScaleOut::One);
        }
      }
      wg_commit();

      if (t + 1 < n_tiles) {
        load_a_direct_16(v0, v1, v2, v3, rm0, rm1, kt_start + t + 1, k_end, t4,
                         div_L, div_OW, H, W, sh, sw, xsn, xsh, xsw, step_w);
      }

      cp_async_wait<2>();
      __syncthreads();
      wg_wait<1>();

      if (t + 1 < n_tiles) {
        pack_4u32_to_rA_half(static_cast<u32>(v0[0]), static_cast<u32>(v0[1]),
                             static_cast<u32>(v0[2]), static_cast<u32>(v0[3]), rA, 0, 0);
        pack_4u32_to_rA_half(static_cast<u32>(v1[0]), static_cast<u32>(v1[1]),
                             static_cast<u32>(v1[2]), static_cast<u32>(v1[3]), rA, 0, 1);
        pack_4u32_to_rA_half(static_cast<u32>(v2[0]), static_cast<u32>(v2[1]),
                             static_cast<u32>(v2[2]), static_cast<u32>(v2[3]), rA, 0, 2);
        pack_4u32_to_rA_half(static_cast<u32>(v3[0]), static_cast<u32>(v3[1]),
                             static_cast<u32>(v3[2]), static_cast<u32>(v3[3]), rA, 0, 3);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          hi0[q] = static_cast<u32>(v0[q] >> 32);
          hi1[q] = static_cast<u32>(v1[q] >> 32);
          hi2[q] = static_cast<u32>(v2[q] >> 32);
          hi3[q] = static_cast<u32>(v3[q] >> 32);
        }
      }

      stage = (stage + 1) & 3;
    }

    wg_wait<0>();
    cp_async_wait<0>();
  }

  #pragma unroll
  for (int d = 0; d < 8; ++d) fence_regs(S[d]);

  int64_t* out = products + static_cast<long long>(sp) * M2 * Cout2;
  #pragma unroll
  for (int r = 0; r < 16; ++r) {
    int row, col;
    clayout_coord(tid, r, row, col);
    const int gr = m0 + row;
    const int gc = n0 + col;
    if (gr < M2 && gc < Cout2) {
      const u64 val = horner_u32_to_u64(
          S[0][r], S[1][r], S[2][r], S[3][r],
          S[4][r], S[5][r], S[6][r], S[7][r]);
      out[static_cast<long long>(gr) * Cout2 + gc] = static_cast<int64_t>(val);
    }
  }
}

__device__ __forceinline__ u64 ldg_cg_u64(const u64* ptr) {
  u64 v;
  asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ void stg_cg_u64(u64* ptr, u64 v) {
  asm volatile("st.global.cg.u64 [%0], %1;" :: "l"(ptr), "l"(v) : "memory");
}

template <class RNG, bool TS1 = false>
__global__ void __launch_bounds__(256) wgrad_fin_c16_kernel(
    const int64_t* __restrict__ prod, u64 seed_m,
    int64_t* __restrict__ z, int splits,
    long long M, int Cout, int ts_k, u64 seed,
    const int64_t* __restrict__ sd, long long sbase,
    int split_ctas, u64* __restrict__ ws_partials,
    unsigned int* __restrict__ ws_counters) {
  MaskBlock<RNG> mblk;
  if (sd) {
    seed_m = static_cast<u64>(sd[sbase + 1]);
    if (ts_k) seed = static_cast<u64>(sd[sbase + 2]);
  }
  __shared__ u64 s_red[8][32][2];
  __shared__ int s_is_last;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row_blk = static_cast<int>(blockIdx.x);
  const int sp_blk = static_cast<int>(blockIdx.y);

  const int co_blocks = Cout >> 4;
  const long long m = static_cast<long long>(row_blk / co_blocks);
  const int co_blk = row_blk - static_cast<int>(m) * co_blocks;
  const int is_rhs1 = lane >> 4;
  const int co = (co_blk << 4) + (lane & 15);

  const long long stride = 4LL * M * Cout;
  const long long off_top = m * 2LL * Cout + static_cast<long long>(is_rhs1 * Cout + co);
  const long long off_bot = (M + m) * 2LL * Cout + static_cast<long long>(is_rhs1 * Cout + co);

  const int sp_per = (splits + split_ctas - 1) / split_ctas;
  const int sp_beg = sp_blk * sp_per;
  const int sp_end = (sp_beg + sp_per < splits) ? (sp_beg + sp_per) : splits;

  u64 v_top = 0ULL, v_bot = 0ULL;
  for (int sp = sp_beg + warp; sp < sp_end; sp += 8) {
    const int64_t* base = prod + static_cast<long long>(sp) * stride;
    v_top += static_cast<u64>(base[off_top]);
    v_bot += static_cast<u64>(base[off_bot]);
  }
  s_red[warp][lane][0] = v_top;
  s_red[warp][lane][1] = v_bot;
  __syncthreads();
  if (warp != 0) return;

  #pragma unroll
  for (int w = 1; w < 8; ++w) {
    v_top += s_red[w][lane][0];
    v_bot += s_red[w][lane][1];
  }

  if (split_ctas > 1) {
    u64* slot = ws_partials + (static_cast<long long>(row_blk) * split_ctas + sp_blk) * 64LL;
    stg_cg_u64(slot + lane, v_top);
    stg_cg_u64(slot + 32 + lane, v_bot);
    __syncwarp();
    __threadfence();
    if (lane == 0) {
      const unsigned int old = atomicAdd(&ws_counters[row_blk], 1u);
      const int last = (old == static_cast<unsigned int>(split_ctas - 1)) ? 1 : 0;
      s_is_last = last;
      if (last) atomicExch(&ws_counters[row_blk], 0u);
    }
    __syncwarp();
    if (!s_is_last) return;

    v_top = 0ULL;
    v_bot = 0ULL;
    const u64* base_slot = ws_partials + static_cast<long long>(row_blk) * split_ctas * 64LL;
    for (int b = 0; b < split_ctas; ++b) {
      v_top += ldg_cg_u64(base_slot + b * 64 + lane);
      v_bot += ldg_cg_u64(base_slot + b * 64 + 32 + lane);
    }
  }

  const u64 p01 = __shfl_xor_sync(0xFFFFFFFFu, v_top, 16);
  const u64 p11 = __shfl_xor_sync(0xFFFFFFFFu, v_bot, 16);
  if (lane >= 16) return;

  const u64 p00 = v_top;
  const u64 p10 = v_bot;
  const long long half = M * Cout;
  const long long idx = m * Cout + co;
  RNG st;
  mask_init(&st, mblk, seed_m, static_cast<u64>(idx), 0);
  const u64 mk = random_u64(&st);
  u64 z0 = opaque_add_u64(p00, mk);
  u64 z1 = pin_bar_u64(opaque_sub_u64(p01, mk));
  z1 = pin_bar_u64(opaque_add_u64(z1, p10));
  z1 = opaque_add_u64(z1, p11);

  const long long e = static_cast<long long>(co) * M + m;
  if (ts_k) {
    RNG stt;
    mask_init(&stt, mblk, seed, static_cast<u64>(e), 0);
    u64 q0, q1;
    ts::ts_biased(&stt, z0, z1, ts_k, &q0, &q1);
    z0 = q0;
    z1 = q1;
  }
  z[e] = static_cast<int64_t>(z0);
  z[half + e] = static_cast<int64_t>(z1);
}

struct WgradFinWorkspace {
  static constexpr int MAX_SLOTS = 2048;
  static constexpr int MAX_COUNTERS = 4096;
  u64* partials[16] = {};
  unsigned int* counters[16] = {};

  bool ensure(int dev, cudaStream_t stream, u64*& p_out, unsigned int*& c_out) {
    if (dev < 0 || dev >= 16) return false;
    if (partials[dev] != nullptr) {
      p_out = partials[dev];
      c_out = counters[dev];
      return true;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
      return false;
    }
    u64* p = nullptr;
    unsigned int* c = nullptr;
    if (cudaMalloc(&p, static_cast<size_t>(MAX_SLOTS) * 64ULL * sizeof(u64)) != cudaSuccess) {
      return false;
    }
    if (cudaMalloc(&c, static_cast<size_t>(MAX_COUNTERS) * sizeof(unsigned int)) != cudaSuccess) {
      cudaFree(p);
      return false;
    }
    if (cudaMemset(c, 0, static_cast<size_t>(MAX_COUNTERS) * sizeof(unsigned int)) != cudaSuccess) {
      cudaFree(p);
      cudaFree(c);
      return false;
    }
    partials[dev] = p;
    counters[dev] = c;
    p_out = p;
    c_out = c;
    return true;
  }
};

static WgradFinWorkspace& get_wgrad_fin_ws() {
  static WgradFinWorkspace ws;
  return ws;
}

void wgrad_fin_launch(
    const int64_t* prod, unsigned long long seed_m, int64_t* z,
    int splits, long long M, int Cout, int ts_k, unsigned long long seed,
    const int64_t* sd, long long sbase, cudaStream_t stream) {
  const int n_row_blks = static_cast<int>(M * (Cout >> 4));
  int split_ctas = 1;
  u64* ws_p = nullptr;
  unsigned int* ws_c = nullptr;
  if (splits >= 32 && n_row_blks <= 192) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (get_wgrad_fin_ws().ensure(dev, stream, ws_p, ws_c)) {
      int target = (396 + n_row_blks - 1) / n_row_blks;
      if (target < 2) target = 2;
      int max_sp = splits / 16;
      if (max_sp < 1) max_sp = 1;
      int max_ws = WgradFinWorkspace::MAX_SLOTS / std::max(1, n_row_blks);
      split_ctas = std::min({16, target, max_sp, max_ws});
      if (split_ctas < 1) split_ctas = 1;
    }
  }
  dim3 grid(static_cast<unsigned>(n_row_blks), static_cast<unsigned>(split_ctas));
  MASKEDML_MASK_DISPATCH((
    wgrad_fin_c16_kernel<RNGSEL, false><<<grid, 256,
        mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
        prod, seed_m, z, splits, M, Cout, ts_k, seed, sd, sbase,
        split_ctas, ws_p, ws_c)));
}

template <int CIN, int HW, int STRIDE>
struct NhwcRingTraits {
  static constexpr int OH = HW / STRIDE;
  static constexpr int OW = HW / STRIDE;
  static constexpr int TILES_PER_IMG = (OH * OW) / 32;
  static constexpr int LOG2_TPI = (TILES_PER_IMG == 32) ? 5 : ((TILES_PER_IMG == 8) ? 3 : 1);
  static constexpr int PREF_DEPTH = (STRIDE == 1) ? 2 : 1;
  static constexpr int RING_ROWS =
      (STRIDE == 1) ? ((HW == 8) ? 16 : 8) : ((HW == 32) ? 10 : 17);
  static constexpr int ROW_U64S = HW * 16;
  static constexpr int PAIRS_PER_CHUNK = HW * 4;
  static constexpr int SX_BYTES = RING_ROWS * ROW_U64S * 8;
};

template <int HW, int STRIDE>
__device__ __forceinline__ int x_ring_slot(int img_i, int hh) {
  if constexpr (STRIDE == 1 && HW == 8) {
    return ((img_i & 1) << 3) | hh;
  } else if constexpr (STRIDE == 1) {
    return hh & 7;
  } else if constexpr (HW == 32) {
    return ((hh & 3) == 3) ? (6 + ((hh >> 2) & 3))
                           : ((((hh >> 2) & 1) * 3) + (hh & 3));
  } else {
    return (hh == 7) ? ((img_i & 1) ? 16 : 7) : hh;
  }
}

template <int CIN, int HW, int STRIDE>
__device__ __forceinline__ void nhwc_ring_copy_row(
    u64* sX_ring, const int64_t* __restrict__ x,
    int n, int img_i, int hh,
    int sh0, int c0, int sh1, int c1, bool has_chunk1, int tid) {
  using Tr = NhwcRingTraits<CIN, HW, STRIDE>;
  const int slot = x_ring_slot<HW, STRIDE>(img_i, hh);
  u64* dst_row = sX_ring + static_cast<size_t>(slot) * Tr::ROW_U64S;
  const int slot_sw = (slot & 3) << 1;

  {
    const int64_t* src0 =
        x + (static_cast<long long>(sh0 * n + img_i) * HW + hh) * (HW * CIN) + c0;
    if (tid < Tr::PAIRS_PER_CHUNK) {
      const int w = tid >> 2;
      const int c_pair = tid & 3;
      const int sw_3b = c_pair ^ (w & 7) ^ ((w >> 3) & 3) ^ slot_sw;
      cp_async_16b_uncond(dst_row + ((w << 4) | (sw_3b << 1)),
                          src0 + w * CIN + (c_pair << 1));
    }
  }
  if (has_chunk1) {
    const int64_t* src1 =
        x + (static_cast<long long>(sh1 * n + img_i) * HW + hh) * (HW * CIN) + c1;
    if constexpr (Tr::PAIRS_PER_CHUNK <= 64) {
      const int tid1 = tid - Tr::PAIRS_PER_CHUNK;
      if (tid1 >= 0 && tid1 < Tr::PAIRS_PER_CHUNK) {
        const int w = tid1 >> 2;
        const int c_pair = tid1 & 3;
        const int sw_3b = (4 | c_pair) ^ (w & 7) ^ ((w >> 3) & 3) ^ slot_sw;
        cp_async_16b_uncond(dst_row + ((w << 4) | (sw_3b << 1)),
                            src1 + w * CIN + (c_pair << 1));
      }
    } else {
      const int w = tid >> 2;
      const int c_pair = tid & 3;
      const int sw_3b = (4 | c_pair) ^ (w & 7) ^ ((w >> 3) & 3) ^ slot_sw;
      cp_async_16b_uncond(dst_row + ((w << 4) | (sw_3b << 1)),
                          src1 + w * CIN + (c_pair << 1));
    }
  }
}

template <int CIN, int HW, int STRIDE>
__device__ __forceinline__ void nhwc_ring_copy_rows_hw8(
    u64* sX_ring, const int64_t* __restrict__ x,
    int n, int dst_img, int h_beg, int h_end,
    int sh0, int c0, int sh1, int c1, bool has_chunk1, int tid) {
  const int row_lane = tid >> 6;
  const int loc = tid & 63;
  const int is_c1 = loc >> 5;
  const int w = (loc & 31) >> 2;
  const int c_pair = loc & 3;
  if (is_c1 == 0 || has_chunk1) {
    const int sh = is_c1 ? sh1 : sh0;
    const int cc = is_c1 ? c1 : c0;
    const int64_t* src_img =
        x + static_cast<long long>(sh * n + dst_img) * (8 * 8 * CIN) +
        cc + w * CIN + (c_pair << 1);
    u64* dst_img_base = sX_ring + ((dst_img & 1) ? (8 * 128) : 0);
    const int w_sw = ((is_c1 << 2) | c_pair) ^ w;
    auto copy_1 = [&](int hh) {
      const int sw_3b = w_sw ^ ((hh & 3) << 1);
      cp_async_16b_uncond(dst_img_base + (hh << 7) + ((w << 4) | (sw_3b << 1)),
                          src_img + hh * (8 * CIN));
    };
    const int h0 = h_beg + row_lane;
    copy_1(h0);
    const int h1 = h0 + 2;
    if (h1 < h_end) copy_1(h1);
    const int h2 = h0 + 4;
    if (h2 < h_end) copy_1(h2);
  }
}

template <int CIN, int HW, int STRIDE>
__device__ __forceinline__ void nhwc_ring_copy_initial(
    u64* sX_ring, const int64_t* __restrict__ x,
    int n, long long kt,
    int sh0, int c0, int sh1, int c1, bool has_chunk1, int tid) {
  using Tr = NhwcRingTraits<CIN, HW, STRIDE>;
  const int img_i = static_cast<int>(kt >> Tr::LOG2_TPI);
  const int t_in = static_cast<int>(kt & (Tr::TILES_PER_IMG - 1));
  int h_beg = 0, h_end = 0;
  if constexpr (STRIDE == 1 && HW == 8) {
    h_beg = (t_in == 0) ? 0 : 3;
    h_end = (t_in == 0) ? 5 : 8;
    nhwc_ring_copy_rows_hw8<CIN, HW, STRIDE>(
        sX_ring, x, n, img_i, h_beg, h_end, sh0, c0, sh1, c1, has_chunk1, tid);
  } else {
    if constexpr (STRIDE == 1 && HW == 32) {
      h_beg = (t_in > 0) ? (t_in - 1) : 0;
      h_end = (t_in < 31) ? (t_in + 2) : 32;
    } else if constexpr (STRIDE == 1 && HW == 16) {
      const int oh_base = t_in << 1;
      h_beg = (oh_base > 0) ? (oh_base - 1) : 0;
      h_end = (oh_base + 2 < 16) ? (oh_base + 3) : 16;
    } else if constexpr (STRIDE == 2 && HW == 32) {
      const int hh_base = t_in << 2;
      h_beg = (hh_base > 0) ? (hh_base - 1) : 0;
      h_end = hh_base + 4;
    } else {
      h_beg = (t_in == 0) ? 0 : 7;
      h_end = (t_in == 0) ? 8 : 16;
    }
    #pragma unroll 1
    for (int hh = h_beg; hh < h_end; ++hh) {
      nhwc_ring_copy_row<CIN, HW, STRIDE>(sX_ring, x, n, img_i, hh, sh0, c0, sh1, c1, has_chunk1, tid);
    }
  }
}

template <int CIN, int HW, int STRIDE>
__device__ __forceinline__ void nhwc_ring_copy_delta(
    u64* sX_ring, const int64_t* __restrict__ x,
    int n, long long kt,
    int sh0, int c0, int sh1, int c1, bool has_chunk1, int tid) {
  using Tr = NhwcRingTraits<CIN, HW, STRIDE>;
  const int img_i = static_cast<int>(kt >> Tr::LOG2_TPI);
  const int t_in = static_cast<int>(kt & (Tr::TILES_PER_IMG - 1));
  int dst_img = img_i, h_beg = 0, h_end = 0;
  if constexpr (STRIDE == 1 && HW == 8) {
    dst_img = (t_in == 0) ? img_i : (img_i + 1);
    h_beg = (t_in == 0) ? 5 : 0;
    h_end = (t_in == 0) ? 8 : 5;
    nhwc_ring_copy_rows_hw8<CIN, HW, STRIDE>(
        sX_ring, x, n, dst_img, h_beg, h_end, sh0, c0, sh1, c1, has_chunk1, tid);
  } else {
    if constexpr (STRIDE == 1 && HW == 32) {
      if (t_in <= 29) {
        h_beg = t_in + 2; h_end = t_in + 3;
      } else if (t_in == 31) {
        dst_img = img_i + 1; h_beg = 0; h_end = 2;
      }
    } else if constexpr (STRIDE == 1 && HW == 16) {
      const int oh_base = t_in << 1;
      if (t_in <= 5) {
        h_beg = oh_base + 3; h_end = oh_base + 5;
      } else if (t_in == 6) {
        h_beg = 15; h_end = 16;
      } else {
        dst_img = img_i + 1; h_beg = 0; h_end = 3;
      }
    } else if constexpr (STRIDE == 2 && HW == 32) {
      const int hh_base = t_in << 2;
      dst_img = (t_in < 7) ? img_i : (img_i + 1);
      h_beg = (t_in < 7) ? (hh_base + 4) : 0;
      h_end = h_beg + 4;
    } else {
      dst_img = (t_in == 0) ? img_i : (img_i + 1);
      h_beg = (t_in == 0) ? 8 : 0;
      h_end = h_beg + 8;
    }
    #pragma unroll 1
    for (int hh = h_beg; hh < h_end; ++hh) {
      nhwc_ring_copy_row<CIN, HW, STRIDE>(sX_ring, x, n, dst_img, hh, sh0, c0, sh1, c1, has_chunk1, tid);
    }
  }
}

template <int CIN, int HW, int STRIDE>
__device__ __forceinline__ void nhwc_ring_load_half(
    const u64* sX_ring, u32 meta, int img_i, int t_in, int t4, int word_hi,
    u32 (&rA)[8][4], int base_limb, int slot0, int slot1) {
  using Tr = NhwcRingTraits<CIN, HW, STRIDE>;
  const bool valid = (meta & 1u) != 0u;
  const int chunk  = static_cast<int>((meta >> 1) & 1u);
  const int c_loc  = static_cast<int>((meta >> 2) & 7u);
  const int dkh    = static_cast<int>((meta >> 5) & 3u) - 1;
  const int dkw    = static_cast<int>((meta >> 7) & 3u) - 1;
  const int raw_p  = (chunk << 2) | (c_loc >> 1);
  const int c_odd  = c_loc & 1;
  const u64* const sX_use =
      (STRIDE == 1 && HW == 8) ? (sX_ring + ((img_i & 1) ? (8 * Tr::ROW_U64S) : 0)) : sX_ring;

  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    int oh, ow_base;
    if constexpr (Tr::OW == 32) {
      oh = t_in;
      ow_base = (h << 4) + (t4 << 2);
    } else if constexpr (Tr::OW == 16) {
      oh = (t_in << 1) + h;
      ow_base = (t4 << 2);
    } else {
      oh = (t_in << 2) + (h << 1) + (t4 >> 1);
      ow_base = (t4 & 1) << 2;
    }
    const int hh = oh * STRIDE + dkh;
    const bool h_ok = valid && (static_cast<unsigned>(hh) < static_cast<unsigned>(HW));
    const int rslot = h_ok ? ((STRIDE == 1 && HW == 8) ? hh : x_ring_slot<HW, STRIDE>(img_i, hh)) : 0;
    const int slot_sw = (rslot & 3) << 1;
    const u32* row_u32 =
        reinterpret_cast<const u32*>(sX_use + static_cast<size_t>(rslot) * Tr::ROW_U64S) + word_hi;
    u32 v[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int w = (ow_base + q) * STRIDE + dkw;
      if (h_ok && (static_cast<unsigned>(w) < static_cast<unsigned>(HW))) {
        const int sw_3b = (HW == 8) ? (raw_p ^ w ^ slot_sw)
                                    : (raw_p ^ (w & 7) ^ ((w >> 3) & 3) ^ slot_sw);
        v[q] = row_u32[((w << 4) | (sw_3b << 1) | c_odd) << 1];
      } else {
        v[q] = 0u;
      }
    }
    pack_4u32_to_rA_half(v[0], v[1], v[2], v[3], rA, base_limb,
                         (h == 0) ? slot0 : slot1);
  }
}

template <int CIN>
__device__ __forceinline__ void nhwc_ring_compute_chunks(
    int m0, int M, int M2, int& sh0, int& c0, int& sh1, int& c1, bool& has_chunk1) {
  const int r_end = (m0 + 64 < M2) ? (m0 + 64) : M2;
  if (m0 < M && r_end > M) {
    sh0 = 0; c0 = CIN - 8;
    sh1 = 1; c1 = 0;
    has_chunk1 = true;
  } else {
    const int sh = (m0 >= M) ? 1 : 0;
    const int ci_lo = (m0 - sh * M) / 9;
    const int ci_hi = ((r_end - 1) - sh * M) / 9;
    sh0 = sh; c0 = ci_lo & ~7;
    sh1 = sh; c1 = c0 + 8;
    has_chunk1 = (ci_hi >= c0 + 8);
  }
}

__device__ __forceinline__ u32 nhwc_ring_encode_row(
    int row, int M, int M2, int sh0, int c0, int c1) {
  if (row >= M2) return 0u;
  const int s = (row >= M) ? 1 : 0;
  const int mm = row - s * M;
  const int ci = mm / 9;
  const int rem = mm - ci * 9;
  const u32 kh = static_cast<u32>(rem / 3);
  const u32 kw = static_cast<u32>(rem % 3);
  const bool in0 = (s == sh0) && (ci >= c0) && (ci < c0 + 8);
  const u32 chunk = in0 ? 0u : 1u;
  const u32 c_loc = static_cast<u32>(in0 ? (ci - c0) : (ci - c1));
  return 1u | (chunk << 1) | (c_loc << 2) | (kh << 5) | (kw << 7);
}

template <int CIN, int HW, int STRIDE>
__global__ void __launch_bounds__(128, 2) wgrad_tc_wgmma_nhwc_smem_kernel(
    const int64_t* __restrict__ x,
    const uint8_t* __restrict__ rhs_u8,
    int64_t* __restrict__ products,
    int n, int M, int M2, int Cout2, int N_tiles_32,
    long long K, long long kslice) {
  using Tr = NhwcRingTraits<CIN, HW, STRIDE>;
  constexpr int SB_STAGES = 4;
  constexpr int SB_STAGE_BYTES = 8 * 1024;

  extern __shared__ __align__(256) u8 smem_raw[];
  u8* const sB_base = smem_raw;
  u64* const sX_ring = reinterpret_cast<u64*>(smem_raw + SB_STAGES * SB_STAGE_BYTES);

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int t4   = lane & 3;

  const int m0   = static_cast<int>(blockIdx.x) * 64;
  const int nt32 = static_cast<int>(blockIdx.y);
  const int n0   = nt32 * 32;
  const int sp   = static_cast<int>(blockIdx.z);

  const long long k_start  = static_cast<long long>(sp) * kslice;
  const long long k_end    = (k_start + kslice < K) ? (k_start + kslice) : K;
  const long long kt_start = k_start >> 5;
  const int n_tiles = (k_start < k_end) ? static_cast<int>((k_end - k_start + 31) >> 5) : 0;

  int sh0, c0, sh1, c1;
  bool has_chunk1;
  nhwc_ring_compute_chunks<CIN>(m0, M, M2, sh0, c0, sh1, c1, has_chunk1);
  const int row0_g = m0 + (warp << 4) + g;
  const u32 meta0 = nhwc_ring_encode_row(row0_g,     M, M2, sh0, c0, c1);
  const u32 meta1 = nhwc_ring_encode_row(row0_g + 8, M, M2, sh0, c0, c1);

  u32 S[8][16];
  #pragma unroll
  for (int d = 0; d < 8; ++d) {
    #pragma unroll
    for (int r = 0; r < 16; ++r) S[d][r] = 0u;
    fence_regs(S[d]);
  }

  if (n_tiles > 0) {
    copy_b_stage_32(sB_base + 0 * SB_STAGE_BYTES, rhs_u8, kt_start, nt32, N_tiles_32, tid);
    nhwc_ring_copy_initial<CIN, HW, STRIDE>(
        sX_ring, x, n, kt_start, sh0, c0, sh1, c1, has_chunk1, tid);
    cp_async_commit();

    if constexpr (Tr::PREF_DEPTH == 2) {
      if (1 < n_tiles) {
        copy_b_stage_32(sB_base + 1 * SB_STAGE_BYTES, rhs_u8, kt_start + 1, nt32, N_tiles_32, tid);
        nhwc_ring_copy_delta<CIN, HW, STRIDE>(
            sX_ring, x, n, kt_start, sh0, c0, sh1, c1, has_chunk1, tid);
      }
      cp_async_commit();
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    u32 rA[8][4];
    int img_cur  = static_cast<int>(kt_start >> Tr::LOG2_TPI);
    int t_in_cur = static_cast<int>(kt_start & (Tr::TILES_PER_IMG - 1));
    nhwc_ring_load_half<CIN, HW, STRIDE>(sX_ring, meta0, img_cur, t_in_cur, t4, 0, rA, 0, 0, 2);
    nhwc_ring_load_half<CIN, HW, STRIDE>(sX_ring, meta1, img_cur, t_in_cur, t4, 0, rA, 0, 1, 3);

    const uint64_t desc_b0 = make_desc_sw32(sB_base);
    for (int t = 0; t < n_tiles; ++t) {
      const long long kt = kt_start + t;
      const int st_cur = t & 3;
      const uint64_t desc_b_cur = desc_add_bytes(desc_b0, static_cast<u32>(st_cur * SB_STAGE_BYTES));

      #pragma unroll
      for (int i = 0; i < 4; ++i) fence_rA(rA[i]);
      wg_arrive();
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 8 - i; ++j) {
          wgmma_64x32x32_u8u8_rs(
              S[i + j], rA[i],
              desc_add_bytes(desc_b_cur, static_cast<u32>(j * 1024)),
              ScaleOut::One);
        }
      }
      wg_commit();

      if constexpr (Tr::PREF_DEPTH == 2) {
        const int st_pref = (t + 2) & 3;
        if (t + 2 < n_tiles) {
          copy_b_stage_32(sB_base + static_cast<size_t>(st_pref) * SB_STAGE_BYTES,
                          rhs_u8, kt + 2, nt32, N_tiles_32, tid);
          nhwc_ring_copy_delta<CIN, HW, STRIDE>(
              sX_ring, x, n, kt + 1, sh0, c0, sh1, c1, has_chunk1, tid);
        }
        cp_async_commit();
      } else {
        const int st_pref = (t + 1) & 3;
        if (t + 1 < n_tiles) {
          copy_b_stage_32(sB_base + static_cast<size_t>(st_pref) * SB_STAGE_BYTES,
                          rhs_u8, kt + 1, nt32, N_tiles_32, tid);
          nhwc_ring_copy_delta<CIN, HW, STRIDE>(
              sX_ring, x, n, kt, sh0, c0, sh1, c1, has_chunk1, tid);
          cp_async_commit();
        }
      }

      if (t > 0) wg_wait<1>();

      nhwc_ring_load_half<CIN, HW, STRIDE>(sX_ring, meta0, img_cur, t_in_cur, t4, 1, rA, 4, 0, 2);
      nhwc_ring_load_half<CIN, HW, STRIDE>(sX_ring, meta1, img_cur, t_in_cur, t4, 1, rA, 4, 1, 3);

      #pragma unroll
      for (int i = 4; i < 8; ++i) fence_rA(rA[i]);
      wg_arrive();
      #pragma unroll
      for (int i = 4; i < 8; ++i) {
        #pragma unroll
        for (int j = 0; j < 8 - i; ++j) {
          wgmma_64x32x32_u8u8_rs(
              S[i + j], rA[i],
              desc_add_bytes(desc_b_cur, static_cast<u32>(j * 1024)),
              ScaleOut::One);
        }
      }
      wg_commit();

      if (t + 1 < n_tiles) {
        if constexpr (Tr::PREF_DEPTH == 2) {
          cp_async_wait<1>();
        } else {
          cp_async_wait<0>();
        }
        __syncthreads();
        wg_wait<1>();
        img_cur  = static_cast<int>((kt + 1) >> Tr::LOG2_TPI);
        t_in_cur = static_cast<int>((kt + 1) & (Tr::TILES_PER_IMG - 1));
        nhwc_ring_load_half<CIN, HW, STRIDE>(sX_ring, meta0, img_cur, t_in_cur, t4, 0, rA, 0, 0, 2);
        nhwc_ring_load_half<CIN, HW, STRIDE>(sX_ring, meta1, img_cur, t_in_cur, t4, 0, rA, 0, 1, 3);
      }
    }
    wg_wait<0>();
    cp_async_wait<0>();
  }

  #pragma unroll
  for (int d = 0; d < 8; ++d) fence_regs(S[d]);

  int64_t* out = products + static_cast<long long>(sp) * M2 * Cout2;
  #pragma unroll
  for (int r = 0; r < 16; ++r) {
    int row, col;
    clayout_coord(tid, r, row, col);
    const int gr = m0 + row;
    const int gc = n0 + col;
    if (gr < M2 && gc < Cout2) {
      const u64 val = horner_u32_to_u64(
          S[0][r], S[1][r], S[2][r], S[3][r],
          S[4][r], S[5][r], S[6][r], S[7][r]);
      out[static_cast<long long>(gr) * Cout2 + gc] = static_cast<int64_t>(val);
    }
  }
}

// Host functions
int wgrad_tc_choose_splits(int M2, int Cout2, long long K) {
  const int ctas_per_sm = 2;
  const int NT = 32;
  const int gridM = (M2 + 63) / 64;
  const int gridN = (Cout2 + NT - 1) / NT;
  const int base_ctas = std::max(1, gridM * gridN);
  const long long k_tiles = (K + 31) / 32;
  if (k_tiles <= 1) return 1;

  const int wave_ctas = std::max(264, ctas_per_sm * 132);
  const int min_sp_ovf = static_cast<int>((k_tiles + 511) / 512);
  const int min_sp_sm = (264 + base_ctas - 1) / base_ctas;
  int sp_min = std::max(min_sp_ovf, min_sp_sm);
  if (sp_min > static_cast<int>(k_tiles)) sp_min = static_cast<int>(k_tiles);

  auto eval_active = [&](int sp_cand) -> int {
    sp_cand = std::max(1, std::min(sp_cand, static_cast<int>(k_tiles)));
    long long tps = (k_tiles + sp_cand - 1) / sp_cand;
    return static_cast<int>((k_tiles + tps - 1) / tps);
  };
  auto wave_eff = [&](int act_sp) -> double {
    const int ctas = act_sp * base_ctas;
    const int waves = (ctas + wave_ctas - 1) / wave_ctas;
    return static_cast<double>(ctas) / (waves * static_cast<double>(wave_ctas));
  };

  int best_sp = eval_active(sp_min);
  if (best_sp * base_ctas < 264) {
    long long tps = (k_tiles + sp_min - 1) / sp_min;
    while (tps > 1 && eval_active(static_cast<int>((k_tiles + tps - 1) / tps)) * base_ctas < 264) {
      --tps;
    }
    best_sp = static_cast<int>((k_tiles + tps - 1) / tps);
  }

  double best_eff = wave_eff(best_sp);
  const int targets[2] = {wave_ctas, 2 * wave_ctas};
  for (int ti = 0; ti < 2; ++ti) {
    if (best_eff >= 0.92) break;
    const int sp_cand = std::min(static_cast<int>(k_tiles / 2), targets[ti] / base_ctas);
    if (sp_cand < sp_min) continue;
    const int act = eval_active(sp_cand);
    const double eff = wave_eff(act);
    if (act * base_ctas >= 264 && eff > best_eff + 0.05) {
      best_sp = act;
      best_eff = eff;
    }
  }

  while ((k_tiles + best_sp - 1) / best_sp > 512) {
    ++best_sp;
  }
  return std::max(1, best_sp);
}

static void ensure_smem_attr(const void* func, int smem_bytes) {
  static const void* cached_fn[1024] = {};
  static int cached_sz[1024] = {};
  for (int i = 0; i < 1024; ++i) {
    if (cached_fn[i] == func && cached_sz[i] >= smem_bytes) return;
    if (cached_fn[i] == nullptr) {
      cudaFuncSetAttribute(func, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
      cached_fn[i] = func;
      cached_sz[i] = smem_bytes;
      return;
    }
  }
  cudaFuncSetAttribute(func, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
}

static inline int detect_nhwc_ring_cfg(
    int Cin, int H, int W, int KH, int KW, int OH, int OW,
    int ph, int pw, int sh, int sw,
    long long K, long long kslice,
    const int64_t* x, long long xsn, long long xsc, long long xsh, long long xsw) {
  if (KH != 3 || KW != 3 || ph != 1 || pw != 1 || sh != sw) return 0;
  if (H != W || OH != OW || OH != H / sh) return 0;
  if ((K & 31) != 0 || (kslice & 31) != 0) return 0;
  if (xsc != 1 || xsw != Cin || xsh != static_cast<long long>(W) * Cin ||
      xsn != static_cast<long long>(H) * W * Cin) return 0;
  if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u) return 0;
  if (sh == 1 && Cin == 16 && H == 32) return 1;
  if (sh == 1 && Cin == 32 && H == 16) return 2;
  if (sh == 1 && Cin == 64 && H ==  8) return 3;
  if (sh == 2 && Cin == 16 && H == 32) return 4;
  if (sh == 2 && Cin == 32 && H == 16) return 5;
  return 0;
}

template <int C_, int H_, int S_>
static inline void launch_sw_nhwc_ring_one(
    dim3 grid, const int64_t* x, const uint8_t* rhs_u8, int64_t* products,
    int n, int M, int M2, int Cout2, int N_tiles_32,
    long long K, long long kslice, cudaStream_t stream) {
  constexpr int SMEM = 4 * 8192 + NhwcRingTraits<C_, H_, S_>::SX_BYTES;
  ensure_smem_attr(reinterpret_cast<const void*>(wgrad_tc_wgmma_nhwc_smem_kernel<C_, H_, S_>), SMEM);
  wgrad_tc_wgmma_nhwc_smem_kernel<C_, H_, S_><<<grid, 128, SMEM, stream>>>(
      x, rhs_u8, products, n, M, M2, Cout2, N_tiles_32, K, kslice);
}

void wgrad_tc_wgmma_launch(
    const int64_t* x, const uint8_t* rhs_u8, int64_t* products,
    int n, int Cin, int H, int W, int KH, int KW,
    int OH, int OW, int ph, int pw, int sh, int sw,
    int Cout2, int splits,
    long long xsn, long long xsc, long long xsh, long long xsw,
    cudaStream_t stream) {
  const int M = Cin * KH * KW;
  const int M2 = 2 * M;
  const long long L = static_cast<long long>(OH) * OW;
  const long long K = static_cast<long long>(n) * L;
  const int N_tiles_32 = (Cout2 + 31) / 32;
  const long long kslice = wgrad_tc_kslice(K, splits);

  dim3 grid(static_cast<unsigned>((M2 + 63) / 64),
            static_cast<unsigned>(N_tiles_32),
            static_cast<unsigned>(splits));

  const int nhwc_cfg = detect_nhwc_ring_cfg(
      Cin, H, W, KH, KW, OH, OW, ph, pw, sh, sw, K, kslice, x, xsn, xsc, xsh, xsw);
  if (nhwc_cfg != 0) {
    if (nhwc_cfg == 1)      launch_sw_nhwc_ring_one<16, 32, 1>(grid, x, rhs_u8, products, n, M, M2, Cout2, N_tiles_32, K, kslice, stream);
    else if (nhwc_cfg == 2) launch_sw_nhwc_ring_one<32, 16, 1>(grid, x, rhs_u8, products, n, M, M2, Cout2, N_tiles_32, K, kslice, stream);
    else if (nhwc_cfg == 3) launch_sw_nhwc_ring_one<64,  8, 1>(grid, x, rhs_u8, products, n, M, M2, Cout2, N_tiles_32, K, kslice, stream);
    else if (nhwc_cfg == 4) launch_sw_nhwc_ring_one<16, 32, 2>(grid, x, rhs_u8, products, n, M, M2, Cout2, N_tiles_32, K, kslice, stream);
    else                    launch_sw_nhwc_ring_one<32, 16, 2>(grid, x, rhs_u8, products, n, M, M2, Cout2, N_tiles_32, K, kslice, stream);
    return;
  }

  const FastDivMod div_L = FastDivMod::make(static_cast<uint32_t>(L));
  const FastDivMod div_OW = FastDivMod::make(static_cast<uint32_t>(OW));
  wgrad_tc_wgmma_kernel<true><<<grid, 128, 0, stream>>>(
      x, rhs_u8, products, n, Cin, H, W, KH, KW, ph, pw, sh, sw,
      M, M2, Cout2, N_tiles_32, K, kslice, div_L, div_OW,
      xsn, xsc, xsh, xsw);
}

void wgrad_tc_install_aes_root(const unsigned int* rk) {
  MASKEDML_AES_ROOT_INSTALL(rk);
}

} // namespace nonllm_tc

