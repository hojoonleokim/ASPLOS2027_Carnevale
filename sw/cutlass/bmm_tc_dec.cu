// Attention products of one decode step
#include <cstdint>
#include <cuda_runtime.h>
#include <curand_kernel.h>

#include "aes_root.cuh"
#include "trunc_ts.cuh"
#include "mask_stream.cuh"

typedef unsigned long long u64;

namespace btd {
template <class RNG> struct is_hwfifo_stream : std::false_type {};
#if defined(MASKEDML_ENABLE_HWFIFO) || defined(MASKEDML_ENABLE_HW_LOWERING)
template <> struct is_hwfifo_stream<HwFifoStream> : std::true_type {};
#endif

template <class RNG>
__device__ __forceinline__ u64 draw64(const MaskBlock<RNG> &mblk, u64 seed,
                                      u64 e) {
#ifdef MASKEDML_ENABLE_HWFIFO
  if constexpr (is_hwfifo_stream<RNG>::value) {
    RNG st;
    mask_init(&st, mblk, seed, e, 0);
    return random_u64(&st);
  }
#endif
  RNG st;
  mask_init(&st, mblk, seed, e, 0);
  const u64 hi = curand(&st);
  const u64 lo = curand(&st);
  return (hi << 32) | lo;
}
template <class RNG>
__device__ __forceinline__ void draw_pair(const MaskBlock<RNG> &mblk, u64 seed,
                                          u64 blk, u64 &v0, u64 &v1) {
#ifdef MASKEDML_ENABLE_HWFIFO
  if constexpr (is_hwfifo_stream<RNG>::value) {
    RNG st;
    mask_init(&st, mblk, seed, blk, 0);
    unsigned int a, b, c, d;
    hwfifo_pop4(&st, a, b, c, d);
    v0 = ((u64)a << 32) | (u64)b;
    v1 = ((u64)c << 32) | (u64)d;
    return;
  }
#endif
  RNG st;
  mask_init(&st, mblk, seed, blk, 0);
  const u64 a = curand(&st), b = curand(&st), c = curand(&st), d = curand(&st);
  v0 = (a << 32) | b;
  v1 = (c << 32) | d;
}

template <class RNG>
__device__ __forceinline__ void
draw_s_pair_or_g8(const MaskBlock<RNG> &mblk, u64 seed, long long e_base,
                  int q, int lane, u64 (&sv)[2]) {
  if constexpr (mask_group_gain<RNG, 8>::value) {
    const int base_lane = lane & ~3;
    const unsigned gmask = 0xFu << base_lane;
    u64 w[8] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
    if (q == 0) {
      typedef mask_group_t<RNG, 8> SB;
      const MaskBlock<SB> bblk = mask_group_blk<SB, RNG>::get(mblk);
      SB stb;
      mask_init_aligned(&stb, bblk, seed, (u64)e_base);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (j) mask_next_index(&stb, bblk, seed, (u64)(e_base + j));
        const u64 hi = curand(&stb);
        const u64 lo = curand(&stb);
        w[j] = (hi << 32) | lo;
      }
    }
    const u64 a0 = __shfl_sync(gmask, w[0], base_lane);
    const u64 a1 = __shfl_sync(gmask, w[1], base_lane);
    const u64 a2 = __shfl_sync(gmask, w[2], base_lane);
    const u64 a3 = __shfl_sync(gmask, w[3], base_lane);
    const u64 a4 = __shfl_sync(gmask, w[4], base_lane);
    const u64 a5 = __shfl_sync(gmask, w[5], base_lane);
    const u64 a6 = __shfl_sync(gmask, w[6], base_lane);
    const u64 a7 = __shfl_sync(gmask, w[7], base_lane);
    sv[0] = (q == 0) ? a0 : (q == 1) ? a2 : (q == 2) ? a4 : a6;
    sv[1] = (q == 0) ? a1 : (q == 1) ? a3 : (q == 2) ? a5 : a7;
  } else {
    const u64 e_even = (u64)(e_base + 2 * q);
    draw_pair(mblk, seed, e_even >> 1, sv[0], sv[1]);
  }
}

template <class RNG>
__device__ __forceinline__ u64 bkey(long long i, long long kk, long long n, long long K,
                                    long long N) {
  if constexpr (mask_group_gain<RNG, 8>::value) {
    const long long kp = ((kk & ~31LL) + 32LL <= K)
                             ? ((kk & ~31LL) | (((kk >> 2) & 3LL) << 3) |
                                (((kk >> 4) & 1LL) << 2) | (kk & 3LL))
                             : kk;
    return (u64)((i * N + n) * K + kp);
  } else {
    return (u64)((i * K + kk) * N + n);
  }
}

__device__ __forceinline__ void split_signed(u64 v, int8_t *s) {
  long long rr = (long long)v;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    int d = (int)(((rr & 255) + 128) & 255) - 128;
    s[j] = (int8_t)d;
    rr = (rr - d) >> 8;
  }
}

__device__ __forceinline__ void mma_s8k16(int (&c)[4], uint32_t a0, uint32_t a1,
                                          uint32_t b0) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
               "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ void planes4(const u64 (&y)[4], uint32_t (&out)[8]) {
  uint32_t lo[4], hi[4];
#pragma unroll
  for (int d = 0; d < 4; ++d) {
    lo[d] = (uint32_t)y[d];
    hi[d] = (uint32_t)(y[d] >> 32);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t sel = (uint32_t)j | ((uint32_t)(4 + j) << 4);
    uint32_t t0 = __byte_perm(lo[0], lo[1], sel);
    uint32_t t1 = __byte_perm(lo[2], lo[3], sel);
    out[j] = __byte_perm(t0, t1, 0x5410u) ^ 0x80808080u;
    t0 = __byte_perm(hi[0], hi[1], sel);
    t1 = __byte_perm(hi[2], hi[3], sel);
    out[4 + j] = __byte_perm(t0, t1, 0x5410u) ^ 0x80808080u;
  }
}

__device__ __forceinline__ u64 horner(const int (&acc)[8][2][4], int v, int r) {
  u64 z = 0;
#pragma unroll
  for (int t = 0; t < 8; ++t)
    z += ((u64)(long long)acc[t][v][r]) << (8 * t);
  return z;
}

__device__ __forceinline__ u64 horner1(const int (&acc)[8][4], int r) {
  u64 z = 0;
#pragma unroll
  for (int t = 0; t < 8; ++t)
    z += ((u64)(long long)acc[t][r]) << (8 * t);
  return z;
}

static __device__ __forceinline__ u64 btd_opaque_add(u64 a, u64 b) {
  u64 r;
  asm volatile("add.u64 %0, %1, %2;" : "=l"(r) : "l"(a), "l"(b));
  return r;
}

static __device__ __forceinline__ u64 btd_pin_bar_u64(u64 x) {
  unsigned int xl = static_cast<unsigned int>(x);
  unsigned int xh = static_cast<unsigned int>(x >> 32);
  unsigned int rl, rh;
  asm volatile("prmt.b32 %0, %2, 0, 0x3210;\n\tprmt.b32 %1, %3, 0, 0x3210;"
               : "=r"(rl), "=r"(rh) : "r"(xl), "r"(xh));
  return (static_cast<u64>(rh) << 32) | static_cast<u64>(rl);
}

__device__ __forceinline__ void
mma_pairs_half(int (&acc)[8][2][4], const int8_t *sA, int pitch, int koff,
               const uint32_t (&B)[2][8], int lane) {
  const int g = lane >> 2, q = lane & 3;
  const int off = koff + q * 4;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int8_t *base = sA + (size_t)i * 16 * pitch;
    const uint32_t a0 = *(const uint32_t *)(base + (size_t)g * pitch + off);
    const uint32_t a1 =
        *(const uint32_t *)(base + (size_t)(g + 8) * pitch + off);
#pragma unroll
    for (int j = 0; j + i < 8; ++j) {
      mma_s8k16(acc[i + j][0], a0, a1, B[0][j]);
      mma_s8k16(acc[i + j][1], a0, a1, B[1][j]);
    }
  }
}

__device__ __forceinline__ void
mma_pairs_half_compact_1v(int (&acc)[8][4], const int8_t *sA, int pitch,
                          int koff, int M_int, const uint32_t (&Bv)[8],
                          int lane) {
  const int g = lane >> 2, q = lane & 3;
  const int off = koff + q * 4;
  const int row_str = 2 * M_int;
  const bool m_live = (g < M_int);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int8_t *base = sA + (size_t)i * row_str * pitch;
    const uint32_t a0 =
        m_live ? *(const uint32_t *)(base + (size_t)g * pitch + off) : 0u;
    const uint32_t a1 =
        m_live ? *(const uint32_t *)(base + (size_t)(M_int + g) * pitch + off)
               : 0u;
#pragma unroll
    for (int j = 0; j + i < 8; ++j) {
      mma_s8k16(acc[i + j], a0, a1, Bv[j]);
    }
  }
}

__device__ __forceinline__ void stage_a(int8_t *sA, u64 *sSum, int pitch,
                                        const int64_t *xb0, const int64_t *xb1,
                                        long long sxm, long long sxk,
                                        long long c0, int M, int tid) {
  constexpr int PER = 16;
  const int slot = tid >> 3, part = tid & 7;
  const int u = slot >> 3, m = slot & 7;
  const int64_t *xb = u ? xb1 : xb0;
  const bool live = (m < M);
  const int64_t *src = xb + (long long)m * sxm + (c0 + (long long)(part * PER)) * sxk;
  u64 sum = 0;
#pragma unroll
  for (int kk = 0; kk < PER; ++kk) {
    const u64 v = live ? (u64)src[(long long)kk * sxk] : 0ULL;
    sum += v;
    int8_t lim[8];
    split_signed(v, lim);
    int8_t *dst = sA + (size_t)slot * pitch + part * PER + kk;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      dst[(size_t)i * 16 * pitch] = lim[i];
  }

  sum += __shfl_xor_sync(0xffffffffu, sum, 1);
  sum += __shfl_xor_sync(0xffffffffu, sum, 2);
  sum += __shfl_xor_sync(0xffffffffu, sum, 4);
  if (part == 0)
    sSum[slot] = sum;
}

static constexpr int PV_A_PITCH = 36;

static __host__ __device__ __forceinline__ int pv_compact_a_bytes(int M) {
  return ((8 * (2 * M) * PV_A_PITCH + 15) & ~15);
}

__device__ __forceinline__ void stage_a_chunk32_compact(
    int8_t *sA, u64 *sSum, const int64_t *xb0, const int64_t *xb1,
    long long sxm, long long sxk, long long c0, int M, int tid,
    bool reset_sum) {
  const int slot = tid >> 3, part = tid & 7;
  const int u = slot >> 3, m = slot & 7;
  const bool live = (m < M);
  const int64_t *xb = u ? xb1 : xb0;
  const int64_t *src =
      xb + (long long)m * sxm + (c0 + (long long)(part * 4)) * sxk;
  const int row_str = 2 * M;
  const int dst_slot = u * M + m;
  u64 sum = 0ULL;
  if (live) {
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const u64 v = (u64)src[(long long)kk * sxk];
      sum += v;
      int8_t lim[8];
      split_signed(v, lim);
      int8_t *dst = sA + (size_t)dst_slot * PV_A_PITCH + part * 4 + kk;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        dst[(size_t)i * row_str * PV_A_PITCH] = lim[i];
    }
  }
  sum += __shfl_xor_sync(0xffffffffu, sum, 1);
  sum += __shfl_xor_sync(0xffffffffu, sum, 2);
  sum += __shfl_xor_sync(0xffffffffu, sum, 4);
  if (part == 0) {
    if (reset_sum)
      sSum[slot] = sum;
    else
      sSum[slot] += sum;
  }
}

struct Args {
  const int64_t *x;
  const int64_t *y;
  int64_t *z;
  u64 *zacc;
  long long h, G, M, K, N;
  long long sx0, sxg, sxm, sxk;
  long long sy0, syg, syk, syn;
  u64 seed_b, seed_rc, seed_t, seed_t2;
  int yrep;
  const int64_t *dseeds;
  long long doff;
  int ts_k, ts_k2;
  long long cmul;
  int KC;
  int pad[2];
};

static constexpr u64 kCenter = 0x8080808080808080ull;

__device__ __forceinline__ void cp_async16(void *smem, const void *gmem) {
  const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s),
               "l"(gmem));
}
__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}
template <int N> __device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

static constexpr int ST_PITCH = 272;
static constexpr int ST_SHARE = 32 * ST_PITCH;
static constexpr int ST_BYTES = 2 * ST_SHARE;
static constexpr int STAGES = 2;
static constexpr int PV_STAGES = 3;

static __host__ __device__ __forceinline__ int pv_compact_smem_bytes(int M) {
  return pv_compact_a_bytes(M) + 128 + PV_STAGES * ST_BYTES;
}

__device__ __forceinline__ void fill_stage_split(int8_t *st, const int64_t *yb0,
                                                 const int64_t *yb1,
                                                 long long KS, long long key0,
                                                 long long dim0, int tid) {
  const int r0 = tid >> 4;
  const int c = tid & 15;
  const long long base_off = (key0 + r0) * KS + dim0 + 2 * c;
  const long long step = 8LL * KS;
  const int64_t *p0 = yb0 + base_off;
  const int64_t *p1 = yb1 + base_off;
  int8_t *d0 = st + r0 * ST_PITCH + c * 16;
  int8_t *d1 = d0 + ST_SHARE;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    cp_async16(d0 + j * (8 * ST_PITCH), p0 + j * step);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    cp_async16(d1 + j * (8 * ST_PITCH), p1 + j * step);
  }
}

template <class RNG>
__device__ __forceinline__ void
derive_and_mma_pv_splitv(const MaskBlock<RNG> &mblk, u64 (&zc0)[2],
                         u64 (&zc1)[2], const int8_t *st, const int8_t *sA,
                         int pitch, int M_int, u64 seed_b, long long i,
                         long long K, long long N, long long kglob0,
                         long long nglob, int warp, int lane) {
  const int g4 = lane >> 2, q = lane & 3;
  constexpr bool kUseCc8 = mask_group_gain<RNG, 8>::value;
  u64 rr_cc[8];
  if constexpr (kUseCc8) {
    typedef mask_group_t<RNG, 8> SB;
    const MaskBlock<SB> bblk = mask_group_blk<SB, RNG>::get(mblk);
    const u64 e0 = bkey<RNG>(i, kglob0 + (long long)q * 4, nglob, K, N);
    SB stb;
    mask_init_aligned(&stb, bblk, seed_b, e0);
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      if (d) mask_next_index(&stb, bblk, seed_b, e0 + (u64)d);
      const u64 hi = curand(&stb);
      const u64 lo = curand(&stb);
      rr_cc[d] = (hi << 32) | lo;
    }
  }
#pragma unroll 1
  for (int half = 0; half < 2; ++half) {
    const int kk0 = half * 16 + q * 4;
    u64 yp0[4], yp1[4];
#ifdef MASKEDML_ENABLE_HWFIFO
    if constexpr (is_hwfifo_stream<RNG>::value) {
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const int kk = kk0 + d;
        const int8_t *p = st + kk * ST_PITCH + (warp * 8 + g4) * 8;
        const u64 r = draw64(mblk, seed_b, bkey<RNG>(i, kglob0 + kk, nglob, K, N));
        yp0[d] = *(const u64 *)(p) + r;
        yp1[d] = *(const u64 *)(p + ST_SHARE) - r;
      }
    } else
#endif
    if constexpr (!kUseCc8) {
#pragma unroll
      for (int p2 = 0; p2 < 2; ++p2) {
        const int kka = kk0 + p2 * 2;
        const u64 e0 = (u64)((i * N + nglob) * K + (kglob0 + kka));
        u64 r0, r1;
        draw_pair(mblk, seed_b, e0 >> 1, r0, r1);
        const int8_t *pa = st + kka * ST_PITCH + (warp * 8 + g4) * 8;
        yp0[p2 * 2 + 0] = *(const u64 *)(pa) + r0;
        yp1[p2 * 2 + 0] = *(const u64 *)(pa + ST_SHARE) - r0;
        yp0[p2 * 2 + 1] = *(const u64 *)(pa + ST_PITCH) + r1;
        yp1[p2 * 2 + 1] = *(const u64 *)(pa + ST_PITCH + ST_SHARE) - r1;
      }
    } else {
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const int kk = kk0 + d;
        const int8_t *p = st + kk * ST_PITCH + (warp * 8 + g4) * 8;
        const u64 y0 = *(const u64 *)(p);
        const u64 y1 = *(const u64 *)(p + ST_SHARE);
        const u64 r = (half == 0) ? rr_cc[d] : rr_cc[4 + d];
        yp0[d] = y0 + r;
        yp1[d] = y1 - r;
      }
    }
    const int koff = half * 16;
    uint32_t B0[8], B1[8];
    planes4(yp0, B0);
    planes4(yp1, B1);
#pragma unroll 1
    for (int v = 0; v < 2; ++v) {
      uint32_t Bv[8];
#pragma unroll
      for (int j = 0; j < 8; ++j)
        Bv[j] = (v == 0) ? B0[j] : B1[j];
      int acc[8][4];
#pragma unroll
      for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int r = 0; r < 4; ++r)
          acc[t][r] = 0;
      mma_pairs_half_compact_1v(acc, sA, pitch, koff, M_int, Bv, lane);
      if (v == 0) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          zc0[c] += horner1(acc, c);
          zc1[c] = btd_pin_bar_u64(btd_opaque_add(zc1[c], horner1(acc, 2 + c)));
        }
      } else {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          zc1[c] = btd_pin_bar_u64(btd_opaque_add(zc1[c], horner1(acc, c)));
          zc1[c] = btd_pin_bar_u64(btd_opaque_add(zc1[c], horner1(acc, 2 + c)));
        }
      }
    }
  }
}

template <class RNG>
__device__ __forceinline__ void
derive_and_mma(const MaskBlock<RNG> &mblk, int (&acc)[8][2][4],
               const int8_t *st, const int8_t *sA, int pitch, int kc,
               u64 seed_b, long long i, long long K, long long N,
               long long kglob0, long long nglob, int warp, int lane) {
  const int g4 = lane >> 2, q = lane & 3;
  constexpr bool kUseCc8 = mask_group_gain<RNG, 8>::value;
  u64 rr_cc[8];
  if constexpr (kUseCc8) {
    typedef mask_group_t<RNG, 8> SB;
    const MaskBlock<SB> bblk = mask_group_blk<SB, RNG>::get(mblk);
    const u64 e0 = bkey<RNG>(i, kglob0 + (long long)q * 4, nglob, K, N);
    SB stb;
    mask_init_aligned(&stb, bblk, seed_b, e0);
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      if (d) mask_next_index(&stb, bblk, seed_b, e0 + (u64)d);
      const u64 hi = curand(&stb);
      const u64 lo = curand(&stb);
      rr_cc[d] = (hi << 32) | lo;
    }
  }
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int kk0 = half * 16 + q * 4;
    u64 yp0[4], yp1[4];
#ifdef MASKEDML_ENABLE_HWFIFO
    if constexpr (is_hwfifo_stream<RNG>::value) {
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const int kk = kk0 + d;
        const int8_t *p = st + (warp * 8 + g4) * ST_PITCH + kk * 8;
        const u64 r = draw64(mblk, seed_b, bkey<RNG>(i, kglob0 + kk, nglob, K, N));
        yp0[d] = *(const u64 *)(p) + r;
        yp1[d] = *(const u64 *)(p + ST_SHARE) - r;
      }
    } else
#endif
    if constexpr (!kUseCc8) {
#pragma unroll
      for (int p2 = 0; p2 < 2; ++p2) {
        const int kka = kk0 + p2 * 2;
        const u64 e0 = (u64)((i * N + nglob) * K + (kglob0 + kka));
        u64 r0, r1;
        draw_pair(mblk, seed_b, e0 >> 1, r0, r1);
        const int8_t *pa = st + (warp * 8 + g4) * ST_PITCH + kka * 8;
        const ulonglong2 v0 = *(const ulonglong2 *)(pa);
        const ulonglong2 v1 = *(const ulonglong2 *)(pa + ST_SHARE);
        yp0[p2 * 2 + 0] = v0.x + r0;
        yp1[p2 * 2 + 0] = v1.x - r0;
        yp0[p2 * 2 + 1] = v0.y + r1;
        yp1[p2 * 2 + 1] = v1.y - r1;
      }
    } else {
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const int kk = kk0 + d;
        const int8_t *p = st + (warp * 8 + g4) * ST_PITCH + kk * 8;
        const u64 y0 = *(const u64 *)(p);
        const u64 y1 = *(const u64 *)(p + ST_SHARE);
        const u64 r = rr_cc[half * 4 + d];
        yp0[d] = y0 + r;
        yp1[d] = y1 - r;
      }
    }
    uint32_t B[2][8];
    planes4(yp0, B[0]);
    planes4(yp1, B[1]);
    mma_pairs_half(acc, sA, pitch, kc * 32 + half * 16, B, lane);
  }
}

static constexpr int QK_PITCH = 128 + 16;
static constexpr int QK_A_BYTES = 8 * 16 * QK_PITCH;
static constexpr int QK_SMEM = QK_A_BYTES + 128 + STAGES * ST_BYTES;

template <class RNG>
__device__ __forceinline__ void qk_kernel_impl(Args A) {
  MaskBlock<RNG> mblk;
  extern __shared__ __align__(16) int8_t storage[];
  int8_t *smem = storage + mask_smem<RNG>::words * sizeof(unsigned int);
  int8_t *sA = smem;
  u64 *sSum = (u64 *)(smem + QK_A_BYTES);
  int8_t *stages = smem + QK_A_BYTES + 128;

  const u64 seed_b = A.dseeds ? (u64)A.dseeds[A.doff] : A.seed_b;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g4 = lane >> 2, q = lane & 3;
  const long long g = blockIdx.y, bh = blockIdx.z;
  const long long i = bh * A.G + g;
  const long long M = A.M, K = A.K, N = A.N;
  const int64_t *xb0 = A.x + bh * A.sx0 + g * A.sxg;
  const int64_t *xb1 = xb0 + A.h * A.sx0;
  const int64_t *yb0 = A.y + bh * A.sy0 + (g / A.yrep) * A.syg;
  const int64_t *yb1 = yb0 + A.h * A.sy0;
  const long long key0 = (long long)blockIdx.x * 32;

  fill_stage_split(stages + 0 * ST_BYTES, yb0, yb1, A.syn, key0, 0, tid);
  cp_commit();
  stage_a(sA, sSum, QK_PITCH, xb0, xb1, A.sxm, A.sxk, 0, (int)M, tid);

  const long long nB = key0 + warp * 8 + g4;
  int acc[8][2][4];
#pragma unroll
  for (int t = 0; t < 8; ++t)
#pragma unroll
    for (int v = 0; v < 2; ++v)
#pragma unroll
      for (int r = 0; r < 4; ++r)
        acc[t][v][r] = 0;

#pragma unroll 1
  for (int kc = 0; kc < 4; ++kc) {
    if (kc + 1 < 4) {
      fill_stage_split(stages + ((kc + 1) & 1) * ST_BYTES, yb0, yb1, A.syn,
                       key0, (kc + 1) * 32, tid);
      cp_commit();
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();
    const int8_t *st = stages + (kc & 1) * ST_BYTES;
    derive_and_mma<RNG>(mblk, acc, st, sA, QK_PITCH, kc,
                                    seed_b, i, K, N,
                                    (long long)kc * 32, nB, warp, lane);
    if (kc < 2)
      __syncthreads();
  }

  const int m = g4;
  if (m >= M)
    return;
  const u64 cc0 = kCenter * sSum[m];
  const u64 cc1 = kCenter * sSum[8 + m];
  int64_t *z0p = A.z + i * M * N;
  int64_t *z1p = A.z + (A.h * A.G + i) * M * N;
  u64 sv_ep[2];
  const u64 seed_rc_ep = A.dseeds ? (u64)A.dseeds[A.doff + 1] : A.seed_rc;
  const long long e_base = i * M * N + (long long)m * N + key0 + warp * 8;
  draw_s_pair_or_g8<RNG>(mblk, seed_rc_ep, e_base, q, lane, sv_ep);
  const u64 s1 = A.dseeds ? (u64)A.dseeds[A.doff + 2] : A.seed_t;
  const u64 s2 = A.dseeds ? (u64)A.dseeds[A.doff + 3] : A.seed_t2;
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const long long n = key0 + warp * 8 + 2 * q + c;
    const long long e = i * M * N + m * N + n;
    u64 v0, v1;
    const u64 s = sv_ep[c];
    const u64 P00 = btd_pin_bar_u64(btd_opaque_add(horner(acc, 0, c), cc0));
    const u64 h01 = horner(acc, 1, c);
    const u64 h10 = horner(acc, 0, 2 + c);
    const u64 h11 = horner(acc, 1, 2 + c);
    v0 = btd_opaque_add(P00, s);
    u64 t = btd_pin_bar_u64(btd_opaque_add(0ULL - s, h01));
    t = btd_pin_bar_u64(btd_opaque_add(t, cc0));
    t = btd_pin_bar_u64(btd_opaque_add(t, h10));
    t = btd_pin_bar_u64(btd_opaque_add(t, cc1));
    t = btd_pin_bar_u64(btd_opaque_add(t, h11));
    v1 = btd_opaque_add(t, cc1);
    if (A.ts_k) {
      long long q0, q1;
      ts::ts_biased_pair<RNG>(mblk, s1, (u64)e, v0, v1, A.ts_k, &q0, &q1);
      v0 = (u64)q0;
      v1 = (u64)q1;
    }
    if (A.cmul) {
      v0 *= (u64)A.cmul;
      v1 *= (u64)A.cmul;
      if (A.ts_k2) {
        long long q0, q1;
        ts::ts_biased_pair<RNG>(mblk, s2, (u64)e, v0, v1, A.ts_k2, &q0, &q1);
        v0 = (u64)q0;
        v1 = (u64)q1;
      }
    }
    z0p[m * N + n] = (int64_t)v0;
    z1p[m * N + n] = (int64_t)v1;
  }
}

template <class RNG, bool PRG2>
__global__ void __launch_bounds__(128, 4) qk_kernel(Args A) {
  qk_kernel_impl<RNG>(A);
}

template <class RNG, bool PRG2>
__global__ void __launch_bounds__(128, 4) pv_kernel(Args A) {
  MaskBlock<RNG> mblk;
  extern __shared__ __align__(16) int8_t storage[];
  int8_t *smem = storage + mask_smem<RNG>::words * sizeof(unsigned int);
  const int M_int = (int)A.M;
  const int a_bytes = pv_compact_a_bytes(M_int);
  int8_t *sA = smem;
  u64 *sSum = (u64 *)(smem + a_bytes);
  int8_t *stages = smem + a_bytes + 128;

  const int KC = A.KC;
  const int Kc = KC * 32;
  const u64 seed_b = A.dseeds ? (u64)A.dseeds[A.doff] : A.seed_b;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g4 = lane >> 2, q = lane & 3;
  const long long g = blockIdx.y, bh = blockIdx.z;
  const long long slice = blockIdx.x >> 2;
  const long long dim0 = (blockIdx.x & 3) * 32;
  const long long i = bh * A.G + g;
  const long long M = A.M, K = A.K, N = A.N;
  const long long Bb = A.h * A.G;
  const int64_t *xb0 = A.x + bh * A.sx0 + g * A.sxg;
  const int64_t *xb1 = xb0 + A.h * A.sx0;
  const int64_t *yb0 = A.y + bh * A.sy0 + (g / A.yrep) * A.syg;
  const int64_t *yb1 = yb0 + A.h * A.sy0;
  const long long k0 = slice * Kc;
  const long long total_chunks = K / 32;
  const long long chunk0 = slice * (long long)KC;
  if (chunk0 >= total_chunks)
    return;
  const int kc_end = (int)min((long long)KC, total_chunks - chunk0);

  fill_stage_split(stages + 0 * ST_BYTES, yb0, yb1, A.syk, k0, dim0, tid);
  cp_commit();
  if (kc_end > 1)
    fill_stage_split(stages + 1 * ST_BYTES, yb0, yb1, A.syk, k0 + 32, dim0, tid);
  cp_commit();

  const long long nB = dim0 + warp * 8 + g4;
  u64 zc0[2] = {0ULL, 0ULL}, zc1[2] = {0ULL, 0ULL}, rsv[2] = {0ULL, 0ULL};
  if (g4 < M) {
    const u64 seed_rc = A.dseeds ? (u64)A.dseeds[A.doff + 1] : A.seed_rc;
    const long long e_base =
        (slice + 1) * Bb * M * N + i * M * N + (long long)g4 * N + dim0 + warp * 8;
    draw_s_pair_or_g8<RNG>(mblk, seed_rc, e_base, q, lane, rsv);
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      zc1[c] = rsv[c];
    }
  }

  int cur_st = 0, nxt_st = 2;
#pragma unroll 1
  for (int kc = 0; kc < kc_end; ++kc) {
    if (kc + 2 < kc_end)
      fill_stage_split(stages + nxt_st * ST_BYTES, yb0, yb1, A.syk,
                       k0 + (long long)(kc + 2) * 32, dim0, tid);
    cp_commit();
    stage_a_chunk32_compact(sA, sSum, xb0, xb1, A.sxm, A.sxk,
                            k0 + (long long)kc * 32, M_int, tid, kc == 0);
    cp_wait<PV_STAGES - 1>();
    __syncthreads();
    const int8_t *st = stages + cur_st * ST_BYTES;
    if (++cur_st == PV_STAGES)
      cur_st = 0;
    if (++nxt_st == PV_STAGES)
      nxt_st = 0;
    derive_and_mma_pv_splitv<RNG>(
        mblk, zc0, zc1, st, sA, PV_A_PITCH, M_int, seed_b, i, K, N,
        k0 + (long long)kc * 32, nB, warp, lane);
    if (kc + 1 < kc_end)
      __syncthreads();
  }

  const int m = g4;
  if (m >= M)
    return;
  const u64 cc0 = kCenter * sSum[m];
  const u64 cc1 = kCenter * sSum[8 + m];
  u64 *zacc0 = A.zacc + i * M * N;
  u64 *zacc1 = A.zacc + Bb * M * N + i * M * N;
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const long long n = dim0 + warp * 8 + 2 * q + c;
    const u64 rs = rsv[c];
    const u64 P00 = zc0[c] + cc0;
    u64 u = btd_opaque_add(zc1[c], cc1);
    u = btd_pin_bar_u64(btd_opaque_add(u, cc1));
    const u64 t = btd_pin_bar_u64(btd_opaque_add(u, cc0));
    atomicAdd(zacc0 + m * N + n, P00);
    atomicAdd(zacc1 + m * N + n, t);
    atomicAdd(zacc1 + m * N + n, 0ULL - rs);
  }
}

template <class RNG>
__global__ void hpc_splitk_init_kernel(u64 *__restrict__ zacc, long long n,
                                       unsigned long long seed_s,
                                       const int64_t *__restrict__ device_seeds,
                                       long long seed_offset) {
  MaskBlock<RNG> mblk;
  if (device_seeds != nullptr)
    seed_s = (u64)device_seeds[seed_offset + 1];
  const long long tid = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if constexpr (mask_group_gain<RNG, 8>::value) {
    const long long e0 = tid * 8;
    if (e0 >= n)
      return;
    typedef mask_group_t<RNG, 8> SB;
    const MaskBlock<SB> bblk = mask_group_blk<SB, RNG>::get(mblk);
    SB stb;
    mask_init_aligned(&stb, bblk, seed_s, (u64)e0);
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      if (d) mask_next_index(&stb, bblk, seed_s, (u64)(e0 + d));
      const u64 hi = curand(&stb);
      const u64 lo = curand(&stb);
      const u64 s = (hi << 32) | lo;
      if (e0 + d < n) {
        zacc[e0 + d] = s;
        zacc[n + e0 + d] = 0ULL - s;
      }
    }
  } else {
    const long long e0 = tid * 2;
    if (e0 >= n)
      return;
    u64 s0, s1;
    draw_pair(mblk, seed_s, (u64)tid, s0, s1);
    zacc[e0] = s0;
    zacc[n + e0] = 0ULL - s0;
    if (e0 + 1 < n) {
      zacc[e0 + 1] = s1;
      zacc[n + e0 + 1] = 0ULL - s1;
    }
  }
}

template <class RNG>
__global__ void
hpc_splitk_fin_kernel(const u64 *__restrict__ zacc, int64_t *__restrict__ z,
                      long long n, int ts_k, int ts_k2, long long cmul,
                      u64 seed_t, u64 seed_t2,
                      const int64_t *__restrict__ dseeds, long long doff) {
  MaskBlock<RNG> mblk;
  const long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (e >= n)
    return;
  u64 v0 = zacc[e], v1 = zacc[n + e];
  if (ts_k) {
    const u64 s1 = dseeds ? (u64)dseeds[doff] : seed_t;
    long long q0, q1;
    ts::ts_biased_pair<RNG>(mblk, s1, (u64)e, v0, v1, ts_k, &q0, &q1);
    v0 = (u64)q0;
    v1 = (u64)q1;
  }
  if (cmul) {
    v0 *= (u64)cmul;
    v1 *= (u64)cmul;
    if (ts_k2) {
      const u64 s2 = dseeds ? (u64)dseeds[doff + 1] : seed_t2;
      long long q0, q1;
      ts::ts_biased_pair<RNG>(mblk, s2, (u64)e, v0, v1, ts_k2, &q0, &q1);
      v0 = (u64)q0;
      v1 = (u64)q1;
    }
  }
  z[e] = (int64_t)v0;
  z[n + e] = (int64_t)v1;
}

} // namespace btd

static void btd_set_smem_once(const void *fn, int bytes, bool *flag) {
  if (!*flag) {
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         bytes);
    *flag = true;
  }
}

template <class RNG>
int bmm_tc_dec_launch_rng(
    const int64_t *x, const int64_t *y, int64_t *z, unsigned long long *zacc,
    long long h, long long G, long long M, long long K, long long N,
    long long sx0, long long sxg, long long sxm, long long sxk, long long sy0,
    long long syg, long long syk, long long syn, unsigned long long seed_r,
    unsigned long long seed_s, long long yrep, const int64_t *device_seeds,
    long long seed_offset, int ts_k, int ts_k2, long long cmul,
    unsigned long long seed_t, unsigned long long seed_t2, cudaStream_t stream) {
  constexpr bool PRG2 = !mask_group_gain<RNG, 8>::value;
  btd::Args A{x,
              y,
              z,
              zacc,
              h,
              G,
              M,
              K,
              N,
              sx0,
              sxg,
              sxm,
              sxk,
              sy0,
              syg,
              syk,
              syn,
              seed_r,
              seed_s,
              seed_t,
              seed_t2,
              (int)yrep,
              device_seeds,
              seed_offset,
              ts_k,
              ts_k2,
              cmul,
              1,
              {}};
  if (M < 1 || M > 8 || h < 1 || G < 1 || h > 65535 || G > 65535)
    return 0;
  if (((uintptr_t)y & 15) != 0)
    return 0;
  const bool yt = (syn != 1);
  if (yt) {
    if (K != 128 || syk != 1 || N % 32 != 0)
      return 0;
    if ((syn * 8) % 16 != 0 || (sy0 * 8) % 16 != 0 || (syg * 8) % 16 != 0)
      return 0;
    dim3 grid((unsigned)(N / 32), (unsigned)G, (unsigned)h);
    const int qk_smem = btd::QK_SMEM + mask_smem<RNG>::words * sizeof(unsigned int);
    static bool attr = false;
    btd_set_smem_once((const void *)btd::qk_kernel<RNG, PRG2>, qk_smem, &attr);
    btd::qk_kernel<RNG, PRG2><<<grid, 128, qk_smem, stream>>>(A);
    return 1;
  }

  if (N != 128 || K % 32 != 0)
    return 0;
  if ((syk * 8) % 16 != 0 || (sy0 * 8) % 16 != 0 || (syg * 8) % 16 != 0)
    return 0;

  const long long total_chunks = K / 32;
  int KC = 8;
  while (KC > 1 && total_chunks < KC)
    KC >>= 1;
  while (KC > 1) {
    const long long nsl_try = (total_chunks + KC - 1) / KC;
    if (4LL * nsl_try * h * G >= 512LL)
      break;
    KC >>= 1;
  }
  const long long nsl_slices = (total_chunks + KC - 1) / KC;
  A.KC = KC;
  const long long n = h * G * M * N;
  const int pv_data_smem = btd::pv_compact_smem_bytes((int)M);
  const int smem =
      pv_data_smem + (int)(mask_smem<RNG>::words * sizeof(unsigned int));
  const int pv_max_smem =
      btd::pv_compact_smem_bytes(8) +
      (int)(mask_smem<RNG>::words * sizeof(unsigned int));
  const int threads = 256;
  const unsigned fb = (unsigned)((n + threads - 1) / threads);
  const long long init_elems =
      mask_group_gain<RNG, 8>::value
          ? ((n + 7) / 8)
          : ((n + 1) / 2);
  const unsigned fb_init = (unsigned)((init_elems + threads - 1) / threads);
  btd::hpc_splitk_init_kernel<RNG>
      <<<fb_init, threads, mask_smem<RNG>::words * sizeof(unsigned int), stream>>>(
          zacc, n, seed_s, device_seeds, seed_offset);
  dim3 grid((unsigned)(4 * nsl_slices), (unsigned)G, (unsigned)h);
  static bool attr = false;
  btd_set_smem_once((const void *)btd::pv_kernel<RNG, PRG2>, pv_max_smem, &attr);
  btd::pv_kernel<RNG, PRG2><<<grid, 128, smem, stream>>>(A);
  btd::hpc_splitk_fin_kernel<RNG>
      <<<fb, threads, mask_smem<RNG>::words * sizeof(unsigned int), stream>>>(
          zacc, z, n, ts_k, ts_k2, cmul, seed_t, seed_t2, device_seeds,
          seed_offset + 2);
  return 1;
}

int bmm_tc_dec_launch(
    const int64_t *x, const int64_t *y, int64_t *z, unsigned long long *zacc,
    long long h, long long G, long long M, long long K, long long N,
    long long sx0, long long sxg, long long sxm, long long sxk, long long sy0,
    long long syg, long long syk, long long syn, unsigned long long seed_r,
    unsigned long long seed_s, long long yrep, const int64_t *device_seeds,
    long long seed_offset, int ts_k, int ts_k2, long long cmul,
    unsigned long long seed_t, unsigned long long seed_t2, cudaStream_t stream) {
  int rc = 0;
  MASKEDML_MASK_DISPATCH(
      (rc = bmm_tc_dec_launch_rng<RNGSEL>(
           x, y, z, zacc, h, G, M, K, N, sx0, sxg, sxm, sxk, sy0, syg, syk, syn,
           seed_r, seed_s, yrep, device_seeds, seed_offset, ts_k, ts_k2, cmul,
           seed_t, seed_t2, stream)));
  return rc;
}

MASKEDML_AES_ROOT_DEFINE
