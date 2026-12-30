// Attention products of BERT (H100)
#include <type_traits>

#include "nonllm_tc_common.cuh"
#include "bert_tc_api.cuh"

#include "aes_root.cuh"
#include "mask_stream.cuh"
#include "trunc_ts.cuh"

namespace nonllm_tc {
namespace {
__device__ __forceinline__ void transpose_4u64_to_8u32(
    const u64 (&v)[4], u32 (&out)[8]) {
  u32 lo[4], hi[4];
  #pragma unroll
  for (int d = 0; d < 4; ++d) {
    lo[d] = static_cast<u32>(v[d]);
    hi[d] = static_cast<u32>(v[d] >> 32);
  }
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const u32 sel = static_cast<u32>(j) | (static_cast<u32>(4 + j) << 4);
    u32 t0 = __byte_perm(lo[0], lo[1], sel);
    u32 t1 = __byte_perm(lo[2], lo[3], sel);
    out[j] = __byte_perm(t0, t1, 0x5410u);
    t0 = __byte_perm(hi[0], hi[1], sel);
    t1 = __byte_perm(hi[2], hi[3], sel);
    out[4 + j] = __byte_perm(t0, t1, 0x5410u);
  }
}

template <class RNG>
__host__ __device__ static constexpr size_t bmm_mask_smem_bytes() {
  return static_cast<size_t>(mask_smem<RNG>::words) * sizeof(unsigned int);
}

template <class RNG>
__host__ __device__ static constexpr size_t bmm_mask_smem_off() {
  return (bmm_mask_smem_bytes<RNG>() + 255ULL) & ~255ULL;
}

template <class RNG>
__device__ __forceinline__ u64 bmm_draw64(RNG* st) {
#ifdef MASKEDML_ENABLE_HWFIFO
  if constexpr (std::is_same<RNG, HwFifoStream>::value) {
    return random_u64(st);
  }
#endif
  if constexpr (mask_philox_stream<RNG>::value) {
    return maskedml_philox::random_u64(st);
  }
  const u64 hi = static_cast<u64>(curand(st));
  const u64 lo = static_cast<u64>(curand(st));
  return (hi << 32) | lo;
}

template <class RNG, class S>
__device__ __forceinline__ void bmm_next_index_guarded(
    S* st, const MaskBlock<S>& sblk, u64 seed, u64 e_next) {
#ifdef MASKEDML_ENABLE_HWFIFO
  if constexpr (!std::is_same<RNG, HwFifoStream>::value) {
    mask_next_index(st, sblk, seed, e_next);
  }
#else
  mask_next_index(st, sblk, seed, e_next);
#endif
}

template <class RNG> struct bmm_is_aes_table_rng : std::false_type {};
template <> struct bmm_is_aes_table_rng<maskedml_aes::AesStream> : std::true_type {};

template <class RNG, int THREADS>
__device__ __forceinline__ void bmm_prep_b_smem_range(
    u8* __restrict__ sB_dst,
    const int64_t* __restrict__ yb0, const int64_t* __restrict__ yb1,
    long long ysk, long long ysn, bool y_vec16,
    int i, int K, int N, int n0, int kt_start, int n_slices,
    const MaskBlock<RNG>& mblk, u64 seed_r, int tid) {
  constexpr int NT = 16;
  constexpr int NT_SHIFT = 4;
  constexpr int NT_MASK  = NT - 1;

  if constexpr (mask_group_gain<RNG, 8>::value) {
    typedef mask_group_t<RNG, 8> SB;
    const MaskBlock<SB> rblk = mask_group_blk<SB, RNG>::get(mblk);
    const int total_items = (n_slices << (2 + NT_SHIFT));
    #pragma unroll 1
    for (int item = tid; item < total_items; item += THREADS) {
      const int n_loc  = item & NT_MASK;
      const int rem    = item >> NT_SHIFT;
      const int k_grp  = rem & 3;
      const int s      = rem >> 2;
      const int k_base = k_grp << 3;
      const int n_glob = n0 + n_loc;
      const int k_glob0 = ((kt_start + s) << 5) + k_base;

      const u64 e0 = (static_cast<u64>(i) * static_cast<u64>(N) + static_cast<u64>(n_glob)) *
                         static_cast<u64>(K) +
                     static_cast<u64>(k_glob0);
      SB st;
      mask_init_aligned(&st, rblk, seed_r, e0);

      #pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int k_off = k_base + (half << 2);
        const long long y_off0 = static_cast<long long>(k_glob0 + (half << 2)) * ysk +
                                 static_cast<long long>(n_glob) * ysn;
        u64 y0_raw[4], y1_raw[4];
        if (y_vec16) {
          const ulonglong2 q00 = *reinterpret_cast<const ulonglong2*>(yb0 + y_off0);
          const ulonglong2 q01 = *reinterpret_cast<const ulonglong2*>(yb0 + y_off0 + 2);
          const ulonglong2 q10 = *reinterpret_cast<const ulonglong2*>(yb1 + y_off0);
          const ulonglong2 q11 = *reinterpret_cast<const ulonglong2*>(yb1 + y_off0 + 2);
          y0_raw[0] = q00.x; y0_raw[1] = q00.y; y0_raw[2] = q01.x; y0_raw[3] = q01.y;
          y1_raw[0] = q10.x; y1_raw[1] = q10.y; y1_raw[2] = q11.x; y1_raw[3] = q11.y;
        } else {
          #pragma unroll
          for (int c = 0; c < 4; ++c) {
            y0_raw[c] = static_cast<u64>(yb0[y_off0 + c * ysk]);
            y1_raw[c] = static_cast<u64>(yb1[y_off0 + c * ysk]);
          }
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int idx8 = (half << 2) + c;
          if (idx8 > 0) {
            bmm_next_index_guarded<RNG>(&st, rblk, seed_r, e0 + static_cast<u64>(idx8));
          }
          const u64 r = bmm_draw64(&st);
          y0_raw[c] = opaque_add_u64(y0_raw[c], r);
          y1_raw[c] = opaque_sub_u64(y1_raw[c], r);
        }
        u32 l0[8], l1[8];
        transpose_4u64_to_8u32(y0_raw, l0);
        transpose_4u64_to_8u32(y1_raw, l1);
        u8* dst = sB_dst + s * 8192;
        const int off0 = swiz32_byte_off(n_loc, k_off);
        const int off1 = swiz32_byte_off(16 + n_loc, k_off);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          *reinterpret_cast<u32*>(dst + j * 1024 + off0) = l0[j];
          *reinterpret_cast<u32*>(dst + j * 1024 + off1) = l1[j];
        }
      }
    }
  } else if constexpr (bmm_is_aes_table_rng<RNG>::value) {
    const int total_items = (n_slices << (4 + NT_SHIFT));
    #pragma unroll 1
    for (int item = tid; item < total_items; item += THREADS) {
      const int n_loc  = item & NT_MASK;
      const int rem    = item >> NT_SHIFT;
      const int k_off  = (rem & 15) << 1;
      const int s      = rem >> 4;
      const int n_glob = n0 + n_loc;
      const int k_glob = ((kt_start + s) << 5) + k_off;

      const u64 e0 = (static_cast<u64>(i) * static_cast<u64>(N) + static_cast<u64>(n_glob)) *
                         static_cast<u64>(K) +
                     static_cast<u64>(k_glob);
      RNG st;
      mask_init(&st, mblk, seed_r, e0, 0);
      const long long y_off = static_cast<long long>(k_glob) * ysk +
                              static_cast<long long>(n_glob) * ysn;
      u32 p0[2][2], p1[2][2];                      // [element][low, high word]
      #pragma unroll
      for (int c = 0; c < 2; ++c) {
        const u64 r = bmm_draw64(&st);
        const u64 q0 = opaque_add_u64(static_cast<u64>(yb0[y_off + c * ysk]), r);
        const u64 q1 = opaque_sub_u64(static_cast<u64>(yb1[y_off + c * ysk]), r);
        p0[c][0] = static_cast<u32>(q0); p0[c][1] = static_cast<u32>(q0 >> 32);
        p1[c][0] = static_cast<u32>(q1); p1[c][1] = static_cast<u32>(q1 >> 32);
      }
      u8* dst0;
      u8* dst1;
      dst0 = sB_dst + s * 8192 + swiz32_byte_off(n_loc, k_off);
      dst1 = sB_dst + s * 8192 + swiz32_byte_off(16 + n_loc, k_off);
      // byte j of both elements, side by side (k_off is even)
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const u32 sel = static_cast<u32>(j & 3) | (static_cast<u32>(4 + (j & 3)) << 4);
        *reinterpret_cast<unsigned short*>(dst0 + j * 1024) = static_cast<unsigned short>(__byte_perm(p0[0][j >> 2], p0[1][j >> 2], sel));
        *reinterpret_cast<unsigned short*>(dst1 + j * 1024) = static_cast<unsigned short>(__byte_perm(p1[0][j >> 2], p1[1][j >> 2], sel));
      }
    }
  } else {
    const int total_items = (n_slices << (3 + NT_SHIFT));
    #pragma unroll 1
    for (int item = tid; item < total_items; item += THREADS) {
      const int n_loc  = item & NT_MASK;
      const int rem    = item >> NT_SHIFT;
      const int k_quad = rem & 7;
      const int s      = rem >> 3;
      const int k_off  = k_quad << 2;
      const int n_glob = n0 + n_loc;
      const int k_glob = ((kt_start + s) << 5) + k_off;

      const long long y_off0 = static_cast<long long>(k_glob) * ysk +
                               static_cast<long long>(n_glob) * ysn;
      u64 y0_raw[4], y1_raw[4];
      if (y_vec16) {
        const ulonglong2 q00 = *reinterpret_cast<const ulonglong2*>(yb0 + y_off0);
        const ulonglong2 q01 = *reinterpret_cast<const ulonglong2*>(yb0 + y_off0 + 2);
        const ulonglong2 q10 = *reinterpret_cast<const ulonglong2*>(yb1 + y_off0);
        const ulonglong2 q11 = *reinterpret_cast<const ulonglong2*>(yb1 + y_off0 + 2);
        y0_raw[0] = q00.x; y0_raw[1] = q00.y; y0_raw[2] = q01.x; y0_raw[3] = q01.y;
        y1_raw[0] = q10.x; y1_raw[1] = q10.y; y1_raw[2] = q11.x; y1_raw[3] = q11.y;
      } else {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          y0_raw[c] = static_cast<u64>(yb0[y_off0 + c * ysk]);
          y1_raw[c] = static_cast<u64>(yb1[y_off0 + c * ysk]);
        }
      }

      const u64 e0 = (static_cast<u64>(i) * static_cast<u64>(N) + static_cast<u64>(n_glob)) *
                         static_cast<u64>(K) +
                     static_cast<u64>(k_glob);
      using SB = typename std::conditional<mask_philox_stream<RNG>::value,
          maskedml_philox::PhiloxStreamG<2, true>, RNG>::type;
      const MaskBlock<SB> rblk = mask_group_blk<SB, RNG>::get(mblk);
      SB st;
      if constexpr (mask_philox_stream<RNG>::value) {
        mask_init_aligned(&st, rblk, seed_r, e0);
      } else {
        mask_init(&st, rblk, seed_r, e0, 0);
      }
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        if (c > 0) {
          bmm_next_index_guarded<RNG>(&st, rblk, seed_r, e0 + static_cast<u64>(c));
        }
        const u64 r = bmm_draw64(&st);
        y0_raw[c] = opaque_add_u64(y0_raw[c], r);
        y1_raw[c] = opaque_sub_u64(y1_raw[c], r);
      }
      u32 l0[8], l1[8];
      transpose_4u64_to_8u32(y0_raw, l0);
      transpose_4u64_to_8u32(y1_raw, l1);
      u8* dst = sB_dst + s * 8192;
      const int off0 = swiz32_byte_off(n_loc, k_off);
      const int off1 = swiz32_byte_off(16 + n_loc, k_off);
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        *reinterpret_cast<u32*>(dst + j * 1024 + off0) = l0[j];
        *reinterpret_cast<u32*>(dst + j * 1024 + off1) = l1[j];
      }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

struct BmmPrefetchX {
  uint4 r0k0_a, r0k0_b;
  uint4 r1k0_a, r1k0_b;
  uint4 r0k1_a, r0k1_b;
  uint4 r1k1_a, r1k1_b;
};

__device__ __forceinline__ void bmm_load_4u64_to_u4x2(
    const int64_t* __restrict__ src, long long xsk, bool vec16,
    uint4& qa, uint4& qb) {
  if (vec16) {
    qa = *reinterpret_cast<const uint4*>(src);
    qb = *reinterpret_cast<const uint4*>(src + 2);
  } else {
    const u64 v0 = static_cast<u64>(src[0]);
    const u64 v1 = static_cast<u64>(src[xsk]);
    const u64 v2 = static_cast<u64>(src[2 * xsk]);
    const u64 v3 = static_cast<u64>(src[3 * xsk]);
    qa = make_uint4(static_cast<u32>(v0), static_cast<u32>(v0 >> 32),
                    static_cast<u32>(v1), static_cast<u32>(v1 >> 32));
    qb = make_uint4(static_cast<u32>(v2), static_cast<u32>(v2 >> 32),
                    static_cast<u32>(v3), static_cast<u32>(v3 >> 32));
  }
}

__device__ __forceinline__ void bmm_load_prefetch_x(
    BmmPrefetchX& pf, const int64_t* __restrict__ xb,
    long long xsm, long long xsk, bool vec16,
    int m0_wg, int k_base, int wtid) {
  const int warp = wtid >> 5;
  const int lane = wtid & 31;
  const int g    = lane >> 2;
  const int t    = lane & 3;
  const int row0 = m0_wg + (warp << 4) + g;
  const int row1 = row0 + 8;
  const int k0   = k_base + (t << 2);
  const int k1   = k0 + 16;
  const int64_t* p0 = xb + static_cast<long long>(row0) * xsm;
  const int64_t* p1 = xb + static_cast<long long>(row1) * xsm;
  bmm_load_4u64_to_u4x2(p0 + static_cast<long long>(k0) * xsk, xsk, vec16, pf.r0k0_a, pf.r0k0_b);
  bmm_load_4u64_to_u4x2(p1 + static_cast<long long>(k0) * xsk, xsk, vec16, pf.r1k0_a, pf.r1k0_b);
  bmm_load_4u64_to_u4x2(p0 + static_cast<long long>(k1) * xsk, xsk, vec16, pf.r0k1_a, pf.r0k1_b);
  bmm_load_4u64_to_u4x2(p1 + static_cast<long long>(k1) * xsk, xsk, vec16, pf.r1k1_a, pf.r1k1_b);
}

__device__ __forceinline__ void bmm_unpack_lo2(uint4 qa, uint4 qb, u32& l0, u32& l1) {
  const u32 p01 = __byte_perm(qa.x, qa.z, 0x5140u);
  const u32 p23 = __byte_perm(qb.x, qb.z, 0x5140u);
  l0 = __byte_perm(p01, p23, 0x5410u);
  l1 = __byte_perm(p01, p23, 0x7632u);
}
__device__ __forceinline__ void bmm_unpack_mid2(uint4 qa, uint4 qb, u32& l2, u32& l3) {
  const u32 p01 = __byte_perm(qa.x, qa.z, 0x7362u);
  const u32 p23 = __byte_perm(qb.x, qb.z, 0x7362u);
  l2 = __byte_perm(p01, p23, 0x5410u);
  l3 = __byte_perm(p01, p23, 0x7632u);
}
__device__ __forceinline__ void bmm_unpack_hi2a(uint4 qa, uint4 qb, u32& l4, u32& l5) {
  const u32 p01 = __byte_perm(qa.y, qa.w, 0x5140u);
  const u32 p23 = __byte_perm(qb.y, qb.w, 0x5140u);
  l4 = __byte_perm(p01, p23, 0x5410u);
  l5 = __byte_perm(p01, p23, 0x7632u);
}
__device__ __forceinline__ void bmm_unpack_hi2b(uint4 qa, uint4 qb, u32& l6, u32& l7) {
  const u32 p01 = __byte_perm(qa.y, qa.w, 0x7362u);
  const u32 p23 = __byte_perm(qb.y, qb.w, 0x7362u);
  l6 = __byte_perm(p01, p23, 0x5410u);
  l7 = __byte_perm(p01, p23, 0x7632u);
}

__device__ __forceinline__ void bmm_unpack_group(
    const BmmPrefetchX& pf, u32 (&rA)[2][4], int grp) {
  if (grp == 0) {
    bmm_unpack_lo2(pf.r0k0_a, pf.r0k0_b, rA[0][0], rA[1][0]);
    bmm_unpack_lo2(pf.r1k0_a, pf.r1k0_b, rA[0][1], rA[1][1]);
    bmm_unpack_lo2(pf.r0k1_a, pf.r0k1_b, rA[0][2], rA[1][2]);
    bmm_unpack_lo2(pf.r1k1_a, pf.r1k1_b, rA[0][3], rA[1][3]);
  } else if (grp == 1) {
    bmm_unpack_mid2(pf.r0k0_a, pf.r0k0_b, rA[0][0], rA[1][0]);
    bmm_unpack_mid2(pf.r1k0_a, pf.r1k0_b, rA[0][1], rA[1][1]);
    bmm_unpack_mid2(pf.r0k1_a, pf.r0k1_b, rA[0][2], rA[1][2]);
    bmm_unpack_mid2(pf.r1k1_a, pf.r1k1_b, rA[0][3], rA[1][3]);
  } else if (grp == 2) {
    bmm_unpack_hi2a(pf.r0k0_a, pf.r0k0_b, rA[0][0], rA[1][0]);
    bmm_unpack_hi2a(pf.r1k0_a, pf.r1k0_b, rA[0][1], rA[1][1]);
    bmm_unpack_hi2a(pf.r0k1_a, pf.r0k1_b, rA[0][2], rA[1][2]);
    bmm_unpack_hi2a(pf.r1k1_a, pf.r1k1_b, rA[0][3], rA[1][3]);
  } else {
    bmm_unpack_hi2b(pf.r0k0_a, pf.r0k0_b, rA[0][0], rA[1][0]);
    bmm_unpack_hi2b(pf.r1k0_a, pf.r1k0_b, rA[0][1], rA[1][1]);
    bmm_unpack_hi2b(pf.r0k1_a, pf.r0k1_b, rA[0][2], rA[1][2]);
    bmm_unpack_hi2b(pf.r1k1_a, pf.r1k1_b, rA[0][3], rA[1][3]);
  }
}

template <class RNG>
__device__ __forceinline__ void bmm_apply_smask_inplace_16_wg(
    u64* __restrict__ sZ0_wg, u64* __restrict__ sZ1_wg,
    const MaskBlock<RNG>& mblk, u64 ss,
    int i, int M, int N, int m0_wg, int col_base, int wtid) {
  typedef typename std::conditional<mask_philox_stream<RNG>::value,
      maskedml_philox::PhiloxStreamG<2, true>, mask_group_t<RNG, 8>>::type S8;
  const MaskBlock<S8> s8blk = mask_group_blk<S8, RNG>::get(mblk);
  const int row  = wtid >> 1;         // 0..63
  const int col0 = (wtid & 1) << 3;
  const u64 eidx0 = (static_cast<u64>(i) * static_cast<u64>(M) +
                     static_cast<u64>(m0_wg + row)) * static_cast<u64>(N) +
                    static_cast<u64>(col_base + col0);
  if constexpr (bmm_is_aes_table_rng<RNG>::value) {
    #pragma unroll 1
    for (int c = 0; c < 8; c += 2) {
      RNG st;
      mask_init(&st, mblk, ss, eidx0 + static_cast<u64>(c), 0);
      const u64 sv0 = bmm_draw64(&st);
      const u64 sv1 = bmm_draw64(&st);
      const int off = row * 16 + col0 + c;
      sZ0_wg[off] = opaque_add_u64(sZ0_wg[off], sv0);
      sZ1_wg[off] = opaque_sub_u64(sZ1_wg[off], sv0);
      sZ0_wg[off + 1] = opaque_add_u64(sZ0_wg[off + 1], sv1);
      sZ1_wg[off + 1] = opaque_sub_u64(sZ1_wg[off + 1], sv1);
    }
  } else {
    S8 st;
    mask_init_aligned(&st, s8blk, ss, eidx0);
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
      if (c > 0) bmm_next_index_guarded<RNG>(&st, s8blk, ss, eidx0 + static_cast<u64>(c));
      const u64 sv = bmm_draw64(&st);
      const int off = row * 16 + col0 + c;
      sZ0_wg[off] = opaque_add_u64(sZ0_wg[off], sv);
      sZ1_wg[off] = opaque_sub_u64(sZ1_wg[off], sv);
    }
  }
}

// Truncation of four outputs
template <class S1, class S2>
__device__ __forceinline__ void bmm_ts_step(
    S1& w1, S2& w2, u64 (&v0)[4], u64 (&v1)[4], int fin_k, int fin_k2, long long cmul) {
  if (fin_k > 0) {
    #pragma unroll
    for (int c = 0; c < 4; ++c) w1.ts(c, v0[c], v1[c], fin_k);
  }
  if (cmul != 0) {
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      v0[c] *= static_cast<u64>(cmul);
      v1[c] *= static_cast<u64>(cmul);
    }
    if (fin_k2 > 0) {
      #pragma unroll
      for (int c = 0; c < 4; ++c) w2.ts(c, v0[c], v1[c], fin_k2);
    }
  }
}
template <class RNG> struct BmmTsOpen {
  const MaskBlock<RNG>& mblk;
  u64 seed, index;
  RNG st;
  __device__ __forceinline__ BmmTsOpen(const MaskBlock<RNG>& b, u64 sd, u64 e) : mblk(b), seed(sd), index(e) {}
  __device__ __forceinline__ void ts(int c, u64& a0, u64& a1, int k) {
    if (c == 0) mask_init(&st, mblk, seed, index, 0);
    ts::ts1_biased_st(&st, a0, a1, k, &a0, &a1);
  }
};
// Random words of a thread for all steps, drawn before the first one
template <int W> struct BmmTsWords {
  unsigned int w[W];
  int at;
  __device__ __forceinline__ void ts(int c, u64& a0, u64& a1, int k) { ts::ts1_biased(w[at + c], a0, a1, k, &a0, &a1); }
};

template <class RNG>
__device__ __forceinline__ void bmm_smem_ts_epilogue_wg(
    const u64* __restrict__ sZ0_wg, const u64* __restrict__ sZ1_wg,
    const MaskBlock<RNG>& mblk,
    int64_t* __restrict__ out,
    int h, int G, int M, int N, int i, int m0_wg, int col_base,
    int fin_k, int fin_k2, long long cmul,
    u64 seed_t, u64 seed_t2,
    const int64_t* __restrict__ device_seeds, int seed_offset,
    int wtid) {
  constexpr int NT = 16;
  const u64 s_ts1 = (fin_k > 0 && device_seeds != nullptr)
                        ? static_cast<u64>(device_seeds[seed_offset + 2])
                        : seed_t;
  const u64 s_ts2 = (cmul != 0 && fin_k2 > 0 && device_seeds != nullptr)
                        ? static_cast<u64>(device_seeds[seed_offset + 3])
                        : seed_t2;
  const long long Bb = static_cast<long long>(h) * static_cast<long long>(G);
  const long long MN = static_cast<long long>(M) * static_cast<long long>(N);
  int64_t* __restrict__ out0 = out + static_cast<long long>(i) * MN;
  int64_t* __restrict__ out1 = out + (Bb + static_cast<long long>(i)) * MN;

  constexpr int ROWS_PER_ITER = (NT == 16) ? 32 : 16;
  constexpr int ITERS         = 64 / ROWS_PER_ITER;
  constexpr int COL_SHIFT     = (NT == 16) ? 2 : 3;
  constexpr int COL_MASK      = (1 << COL_SHIFT) - 1;

  const int row_base = wtid >> COL_SHIFT;
  const int col0     = (wtid & COL_MASK) << 2;
  const auto load = [&](int row, u64 (&v0)[4], u64 (&v1)[4]) {
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      v0[c] = sZ0_wg[row * NT + col0 + c];
      v1[c] = sZ1_wg[row * NT + col0 + c];
    }
  };
  const auto store = [&](long long loc_off, const u64 (&v0)[4], const u64 (&v1)[4]) {
    *reinterpret_cast<ulonglong2*>(out0 + loc_off)     = make_ulonglong2(v0[0], v0[1]);
    *reinterpret_cast<ulonglong2*>(out0 + loc_off + 2) = make_ulonglong2(v0[2], v0[3]);
    *reinterpret_cast<ulonglong2*>(out1 + loc_off)     = make_ulonglong2(v1[0], v1[1]);
    *reinterpret_cast<ulonglong2*>(out1 + loc_off + 2) = make_ulonglong2(v1[2], v1[3]);
  };
  const long long off0 = static_cast<long long>(m0_wg + row_base) * N + static_cast<long long>(col_base + col0);

  if constexpr (mask_block_words<RNG>::value == 16) {
    static_assert(4 * ITERS <= 16, "one block holds the thread's words");
    const u64 e0 = static_cast<u64>(static_cast<long long>(i) * MN + off0);
    BmmTsWords<4 * ITERS> w1, w2;
    #pragma unroll
    for (int j = 0; j < 4 * ITERS; ++j) w1.w[j] = w2.w[j] = 0u;
    if (fin_k > 0) {
      RNG st;
      mask_init(&st, mblk, s_ts1, e0, 0);
      #pragma unroll
      for (int j = 0; j < 4 * ITERS; ++j) w1.w[j] = curand(&st);
    }
    if (cmul != 0 && fin_k2 > 0) {
      RNG st;
      mask_init(&st, mblk, s_ts2, e0, 0);
      #pragma unroll
      for (int j = 0; j < 4 * ITERS; ++j) w2.w[j] = curand(&st);
    }
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
      u64 v0[4], v1[4];
      load(row_base + it * ROWS_PER_ITER, v0, v1);
      w1.at = w2.at = 4 * it;
      bmm_ts_step(w1, w2, v0, v1, fin_k, fin_k2, cmul);
      store(off0 + static_cast<long long>(it * ROWS_PER_ITER) * N, v0, v1);
    }
  } else {
    #pragma unroll 1
    for (int it = 0; it < ITERS; ++it) {
      const long long loc_off = off0 + static_cast<long long>(it * ROWS_PER_ITER) * N;
      const u64 eidx0 = static_cast<u64>(static_cast<long long>(i) * MN + loc_off);
      u64 v0[4], v1[4];
      load(row_base + it * ROWS_PER_ITER, v0, v1);
      BmmTsOpen<RNG> w1(mblk, s_ts1, eidx0), w2(mblk, s_ts2, eidx0);
      bmm_ts_step(w1, w2, v0, v1, fin_k, fin_k2, cmul);
      store(loc_off, v0, v1);
    }
  }
}

template <bool FIRST_STEP>
__device__ __forceinline__ void wgmma_bmm_kslice_sw_rs(
    u32 (&S)[8][16], u32 (&rA)[2][2][4],
    const BmmPrefetchX& pf, const u8* __restrict__ sB_cur) {
  const uint64_t desc_b0 = make_desc_sw32(sB_cur);
  bmm_unpack_group(pf, rA[0], 0);
  fence_rA(rA[0][0]);
  fence_rA(rA[0][1]);
  #pragma unroll
  for (int grp = 0; grp < 4; ++grp) {
    const int cur = grp & 1;
    const int nxt = cur ^ 1;
    const int i0  = grp << 1;
    const int i1  = i0 + 1;
    wg_arrive();
    #pragma unroll
    for (int j = 0; j < 8 - i0; ++j) {
      const ScaleOut sc = (FIRST_STEP && grp == 0) ? ScaleOut::Zero : ScaleOut::One;
      wgmma_64x32x32_u8u8_rs(S[i0 + j], rA[cur][0], desc_add_bytes(desc_b0, j * 1024), sc);
    }
    #pragma unroll
    for (int j = 0; j < 8 - i1; ++j) {
      wgmma_64x32x32_u8u8_rs(S[i1 + j], rA[cur][1], desc_add_bytes(desc_b0, j * 1024), ScaleOut::One);
    }
    wg_commit();
    if constexpr (!FIRST_STEP) {
      wg_wait<1>();
    } else if (grp >= 1) {
      wg_wait<1>();
    }
    if (grp + 1 < 4) {
      bmm_unpack_group(pf, rA[nxt], grp + 1);
      fence_rA(rA[nxt][0]);
      fence_rA(rA[nxt][1]);
    }
  }
}

template <class RNG, int NUM_WGS, bool SPLIT_K, bool CACHE_B_ALL, bool FUSED_B>
__global__ void __launch_bounds__(NUM_WGS * 128, (NUM_WGS == 1 ? 2 : 1))
bmm_h64_tc_wgmma_kernel(const int64_t* __restrict__ x,
                        const int64_t* __restrict__ y,
                        const u8* __restrict__ B_u8,
                        int64_t* __restrict__ out,
                        int h, int G, int M, int K, int N,
                        long long xs0, long long xsg, long long xsm, long long xsk,
                        long long ys0, long long ysg, long long ysk, long long ysn, int yrep,
                        u64 seed_r, u64 seed_s,
                        const int64_t* __restrict__ device_seeds, int seed_offset,
                        int fin_k, int fin_k2, long long cmul,
                        u64 seed_t, u64 seed_t2,
                        int sk, u64* __restrict__ sk_partials,
                        unsigned int* __restrict__ sk_counters) {
  MaskBlock<RNG> mblk;
  extern __shared__ __align__(256) u8 smem_raw[];
  u8* smem = smem_raw + bmm_mask_smem_off<RNG>();

  constexpr int THREADS    = NUM_WGS * 128;

  const int tid    = threadIdx.x;
  const int wg_id  = (NUM_WGS == 2) ? (tid >> 7) : 0;
  const int wtid   = tid & 127;
  const int m_blk  = static_cast<int>(blockIdx.x);
  const int m0_cta = m_blk * (NUM_WGS * 64);
  const int m0_wg  = m0_cta + (wg_id << 6);
  const int nt     = static_cast<int>(blockIdx.y);
  const int n0     = nt * 16;
  const int bz     = static_cast<int>(blockIdx.z);
  const int i      = bz;
  const int bh     = i / G;
  const int g      = i - bh * G;

  const int ktiles    = K >> 5;
  const int kt_beg    = 0;
  const int kt_end    = ktiles;
  if (kt_beg >= kt_end) return;
  const int n_steps = kt_end - kt_beg;

  const int64_t* xb0 = x + static_cast<long long>(bh) * xs0 + static_cast<long long>(g) * xsg;
  const int64_t* xb1 = xb0 + static_cast<long long>(h) * xs0;
  const bool vec16_0 = (xsk == 1) && ((reinterpret_cast<uintptr_t>(xb0) & 15ULL) == 0) && ((xsm & 1LL) == 0);
  const bool vec16_1 = (xsk == 1) && ((reinterpret_cast<uintptr_t>(xb1) & 15ULL) == 0) && ((xsm & 1LL) == 0);

  const int64_t* yb0 = (y + static_cast<long long>(bh) * ys0 +
                                  static_cast<long long>(g / yrep) * ysg);
  const int64_t* yb1 = (yb0 + static_cast<long long>(h) * ys0);
  const bool y_vec16 = (ysk == 1) &&
                       ((reinterpret_cast<uintptr_t>(yb0) & 15ULL) == 0) &&
                       ((reinterpret_cast<uintptr_t>(yb1) & 15ULL) == 0) &&
                       ((ysn & 1LL) == 0);
  const u64 sr = (device_seeds != nullptr)
                     ? static_cast<u64>(device_seeds[seed_offset + 0])
                     : seed_r;

  const int ntiles = N >> 4;
  const size_t b_base_tile = (static_cast<size_t>(i) * static_cast<size_t>(ntiles) +
                              static_cast<size_t>(nt)) * static_cast<size_t>(ktiles);

  const int b_slots = n_steps;
  u8* sB_buf = smem;
  u8* sZ_base = (smem + static_cast<size_t>(b_slots) * 8192ULL);

  bmm_prep_b_smem_range<RNG, THREADS>(
      sB_buf, yb0, yb1, ysk, ysn, y_vec16, i, K, N, n0, kt_beg, n_steps, mblk, sr, tid);
  __syncthreads();

  u32 S[8][16];
  #pragma unroll
  for (int t = 0; t < 8; ++t) {
    #pragma unroll
    for (int r = 0; r < 16; ++r) S[t][r] = 0u;
    fence_regs(S[t]);
  }

  {
    BmmPrefetchX pf;
    bmm_load_prefetch_x(pf, xb0, xsm, xsk, vec16_0, m0_wg, kt_beg * 32, wtid);
    u32 rA[2][2][4];
    wgmma_bmm_kslice_sw_rs<true>(S, rA, pf, sB_buf);
    #pragma unroll 1
    for (int step = 1; step < n_steps; ++step) {
      bmm_load_prefetch_x(pf, xb0, xsm, xsk, vec16_0, m0_wg, (kt_beg + step) * 32, wtid);
      wgmma_bmm_kslice_sw_rs<false>(S, rA, pf, sB_buf + step * 8192);
    }
    wg_wait<0>();
  }
  #pragma unroll
  for (int t = 0; t < 8; ++t) fence_regs(S[t]);

  u64* sZ0_wg = reinterpret_cast<u64*>(sZ_base + wg_id * 16384);
  u64* sZ1_wg = sZ0_wg + 1024;

  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    const u64 p00 = horner_u32_to_u64(
        S[0][e], S[1][e], S[2][e], S[3][e], S[4][e], S[5][e], S[6][e], S[7][e]);
    const u64 p01 = horner_u32_to_u64(
        S[0][8 + e], S[1][8 + e], S[2][8 + e], S[3][8 + e],
        S[4][8 + e], S[5][8 + e], S[6][8 + e], S[7][8 + e]);
    int row, col;
    clayout_coord(wtid, e, row, col);
    sZ0_wg[row * 16 + col] = p00;
    sZ1_wg[row * 16 + col] = p01;
  }

  __syncthreads();
  const u64 ss = device_seeds ? static_cast<u64>(device_seeds[seed_offset + 1]) : seed_s;
  bmm_apply_smask_inplace_16_wg<RNG>(sZ0_wg, sZ1_wg, mblk, ss, i, M, N, m0_wg, n0, wtid);
  __syncthreads();

  #pragma unroll
  for (int t = 0; t < 8; ++t) {
    #pragma unroll
    for (int r = 0; r < 16; ++r) S[t][r] = 0u;
    fence_regs(S[t]);
  }

  {
    BmmPrefetchX pf;
    bmm_load_prefetch_x(pf, xb1, xsm, xsk, vec16_1, m0_wg, kt_beg * 32, wtid);
    u32 rA[2][2][4];
    wgmma_bmm_kslice_sw_rs<true>(S, rA, pf, sB_buf);
    #pragma unroll 1
    for (int step = 1; step < n_steps; ++step) {
      bmm_load_prefetch_x(pf, xb1, xsm, xsk, vec16_1, m0_wg, (kt_beg + step) * 32, wtid);
      wgmma_bmm_kslice_sw_rs<false>(S, rA, pf, sB_buf + step * 8192);
    }
    wg_wait<0>();
  }
  #pragma unroll
  for (int t = 0; t < 8; ++t) fence_regs(S[t]);

  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    const u64 p10 = horner_u32_to_u64(
        S[0][e], S[1][e], S[2][e], S[3][e], S[4][e], S[5][e], S[6][e], S[7][e]);
    const u64 p11 = horner_u32_to_u64(
        S[0][8 + e], S[1][8 + e], S[2][8 + e], S[3][8 + e],
        S[4][8 + e], S[5][8 + e], S[6][8 + e], S[7][8 + e]);
    int row, col;
    clayout_coord(wtid, e, row, col);
    const int off = row * 16 + col;
    const u64 t1_p10 = pin_bar_u64(opaque_add_u64(sZ1_wg[off], p10));
    sZ1_wg[off] = opaque_add_u64(t1_p10, p11);
  }

  __syncthreads();
  bmm_smem_ts_epilogue_wg<RNG>(
      sZ0_wg, sZ1_wg, mblk, out, h, G, M, N, i, m0_wg, n0,
      fin_k, fin_k2, cmul, seed_t, seed_t2, device_seeds, seed_offset, wtid);
}

template <class RNG, int NUM_WGS>
static void launch_sw_kernel_impl(const BertBmmH64Params& p, cudaStream_t stream) {
  const long long Bb = p.h * p.G;
  const int yrep = (p.yrep > 0) ? static_cast<int>(p.yrep) : 1;
  const size_t m_off = bmm_mask_smem_off<RNG>();
  const size_t b_bytes = static_cast<size_t>(p.K >> 5) * 8192ULL;
  const size_t z_bytes = static_cast<size_t>(NUM_WGS) * 16384ULL;
  const size_t smem_bytes = m_off + b_bytes + z_bytes;
  static size_t max_set = 0;
  if (smem_bytes > 47 * 1024 && smem_bytes > max_set) {
    cudaFuncSetAttribute(bmm_h64_tc_wgmma_kernel<RNG, NUM_WGS, false, true, true>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(smem_bytes));
    max_set = smem_bytes;
  }
  const int m_tiles = static_cast<int>(p.M / (NUM_WGS * 64));
  dim3 grid(static_cast<unsigned>(m_tiles),
            static_cast<unsigned>(p.N >> 4),
            static_cast<unsigned>(Bb));
  bmm_h64_tc_wgmma_kernel<RNG, NUM_WGS, false, true, true>
      <<<grid, NUM_WGS * 128, smem_bytes, stream>>>(
          p.x, p.y, nullptr, p.out,
          static_cast<int>(p.h), static_cast<int>(p.G), static_cast<int>(p.M),
          static_cast<int>(p.K), static_cast<int>(p.N),
          p.xs0, p.xsg, p.xsm, p.xsk,
          p.ys0, p.ysg, p.ysk, p.ysn, yrep,
          p.seed_r, p.seed_s, p.device_seeds, static_cast<int>(p.seed_offset),
          p.fin_k, p.fin_k2, p.cmul, p.seed_t, p.seed_t2,
          1, nullptr, nullptr);
}

template <class RNG>
static int launch_bmm_h64_tc_fused_rng(
    const BertBmmH64Params& p, cudaStream_t stream) {
  const long long ctas_2wg = (p.M >> 7) * (p.N >> 4) * (p.h * p.G);
  if (p.M % 128 == 0 && ctas_2wg >= 96)
    launch_sw_kernel_impl<RNG, 2>(p, stream);
  else
    launch_sw_kernel_impl<RNG, 1>(p, stream);
  return (p.fin_k > 0 || p.cmul != 0) ? 2 : 1;
}

}  // namespace

bool bert_bmm_h64_supported(long long h, long long G, long long M, long long K, long long N) {
  return h > 0 && G > 0 && M > 0 && K > 0 && N > 0 &&
         (M % 64 == 0) && (K % 32 == 0) && K <= 128 && (N % 16 == 0) &&
         (h * G <= 65535);
}

// A truncation with one random word holds for shifts up to 29.
int bert_bmm_h64_tc_launch(const BertBmmH64Params& p, cudaStream_t stream) {
  if (!bert_bmm_h64_supported(p.h, p.G, p.M, p.K, p.N)) return 0;
  if (p.fin_k > ts::TS1_MAX_K || p.fin_k2 > ts::TS1_MAX_K) return 0;
#ifdef MASKEDML_ENABLE_HWFIFO
  if (mask_rng_choice() == MASK_RNG_HWFIFO) {
    return launch_bmm_h64_tc_fused_rng<HwFifoStream>(p, stream);
  }
#endif
  int rc = 0;
  MASKEDML_MASK_DISPATCH((rc = launch_bmm_h64_tc_fused_rng<RNGSEL>(p, stream)));
  return rc;
}

void maskedml_aes_set_root_bert_bmm_h64(const unsigned int* rk) {
  MASKEDML_AES_ROOT_INSTALL(rk);
}

}  // namespace nonllm_tc

