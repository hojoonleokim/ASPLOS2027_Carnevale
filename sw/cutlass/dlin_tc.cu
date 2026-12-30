// Linear layers of one decode step
#include <cstdint>
#include <stdexcept>
#include <cuda_runtime.h>
#include <curand_kernel.h>

#include "aes_root.cuh"
#include "gemm_int.h"
#include "trunc_ts.cuh"

typedef unsigned long long u64;

namespace dlin {
__device__ __forceinline__ u64 dlin_opaque_xor_u64(u64 a, u64 b) {
  u64 r;
  asm volatile("xor.b64 %0, %1, %2;" : "=l"(r) : "l"(a), "l"(b));
  return r;
}

__device__ __forceinline__ void dlin_ts_b2a_opaque(
    u64 rbit, u64 rrbbit, u64 rr, u64 x0, u64 x1, u64 *s0, u64 *s1) {
  const u64 rA0 = rbit - rr;
  const u64 rB0 = dlin_opaque_xor_u64(rbit, rrbbit);
  const u64 m0  = dlin_opaque_xor_u64(x0, rB0);
  const u64 m1  = dlin_opaque_xor_u64(x1, rrbbit);
  const u64 z   = m0 ^ m1;
  *s0 = z ? (1ULL - rA0) : rA0;
  *s1 = z ? (0ULL - rr)  : rr;
}

template <class RNG>
__device__ __forceinline__ void dlin_ts_biased_opaque(
    RNG *st, u64 x0, u64 x1, int k, u64 *q0, u64 *q1) {
#ifdef MASKEDML_ENABLE_HW_LOWERING
  if constexpr (std::is_same<RNG, HwFifoStream>::value) {
    ts::ts_biased(st, x0, x1, k, q0, q1);
    return;
  }
#endif
#if MASKEDML_TRUNC_VARIANT
  ts::ts_biased(st, x0, x1, k, q0, q1);
  return;
#endif
  const u64 bias = 1ULL << 62;
  const u64 c = x0 + bias;
  const u64 r = 0ULL - x1;
  const u64 lowmask = (1ULL << 63) - 1ULL;
  const int sh = 63 - k;
  const u64 cp = (c & lowmask) >> k;
  const u64 rp = (r & lowmask) >> k;
  const u64 u = c >> 63;
  const u64 v = r >> 63;
  const u64 rw = (u64)curand(st);
  const u64 hi = (u64)curand(st);
  const u64 lo = (u64)curand(st);
  const u64 rr = (hi << 32) | lo;
  u64 cs0, cs1;
  dlin_ts_b2a_opaque(rw & 1ULL, (rw >> 1) & 1ULL, rr, u, v, &cs0, &cs1);
  *q0 = (cp + (cs0 << sh)) - (bias >> k);
  *q1 = (0ULL - rp) + (cs1 << sh);
}

template <class RNG>
__device__ __forceinline__ void dlin_ts_biased_pair_opaque(
    const MaskBlock<RNG> &mblk, u64 seed, u64 key, u64 x0, u64 x1, int k,
    long long *q0, long long *q1) {
  if constexpr (mask_is_nodraw<RNG>::value) {
    *q0 = static_cast<long long>(x0);
    *q1 = static_cast<long long>(x1);
    return;
  } else {
    RNG st;
    mask_init(&st, mblk, seed, key, 0);
    u64 a0, a1;
    dlin_ts_biased_opaque(&st, x0, x1, k, &a0, &a1);
    *q0 = static_cast<long long>(a0);
    *q1 = static_cast<long long>(a1);
  }
}

template <class RNG>
__device__ __forceinline__ void dlin_ts1_group4(const MaskBlock<RNG> &mblk, u64 seed, int col0,
                                                u64 (&r0)[4], u64 (&r1)[4], int k) {
  RNG st;
  mask_init(&st, mblk, seed, (u64)(col0 >> 2), 0);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    u64 q0, q1;
    ts::ts1_biased_st(&st, r0[i], r1[i], k, &q0, &q1);
    r0[i] = q0;
    r1[i] = q1;
  }
}

static inline bool dlin_one_word_ok(int log2_div) { return log2_div >= 1 && log2_div <= ts::TS1_MAX_K; }

__device__ __forceinline__ void dlin_unpack4_u64_to_8limbs(
    uint4 qa, uint4 qb, uint32_t &l0, uint32_t &l1, uint32_t &l2, uint32_t &l3,
    uint32_t &l4, uint32_t &l5, uint32_t &l6, uint32_t &l7) {
  const uint32_t p01_lo = __byte_perm(qa.x, qa.z, 0x5140);
  const uint32_t p01_hi = __byte_perm(qa.x, qa.z, 0x7362);
  const uint32_t p23_lo = __byte_perm(qb.x, qb.z, 0x5140);
  const uint32_t p23_hi = __byte_perm(qb.x, qb.z, 0x7362);
  l0 = __byte_perm(p01_lo, p23_lo, 0x5410);
  l1 = __byte_perm(p01_lo, p23_lo, 0x7632);
  l2 = __byte_perm(p01_hi, p23_hi, 0x5410);
  l3 = __byte_perm(p01_hi, p23_hi, 0x7632);

  const uint32_t q01_lo = __byte_perm(qa.y, qa.w, 0x5140);
  const uint32_t q01_hi = __byte_perm(qa.y, qa.w, 0x7362);
  const uint32_t q23_lo = __byte_perm(qb.y, qb.w, 0x5140);
  const uint32_t q23_hi = __byte_perm(qb.y, qb.w, 0x7362);
  l4 = __byte_perm(q01_lo, q23_lo, 0x5410);
  l5 = __byte_perm(q01_lo, q23_lo, 0x7632);
  l6 = __byte_perm(q01_hi, q23_hi, 0x5410);
  l7 = __byte_perm(q01_hi, q23_hi, 0x7632);
}

__device__ __forceinline__ void dlin_load2_i64(const int64_t *p, u64 &a,
                                               u64 &b) {
  if ((((uintptr_t)p) & 15) == 0) {
    const longlong2 v = *reinterpret_cast<const longlong2 *>(p);
    a = (u64)v.x;
    b = (u64)v.y;
  } else {
    a = (u64)p[0];
    b = (u64)p[1];
  }
}

__device__ __forceinline__ void dlin_store2_i64(int64_t *p, u64 a, u64 b) {
  if ((((uintptr_t)p) & 15) == 0) {
    *reinterpret_cast<ulonglong2 *>(p) = make_ulonglong2(a, b);
  } else {
    p[0] = (int64_t)a;
    p[1] = (int64_t)b;
  }
}

struct Args {
  const int8_t *A;
  const int8_t *B;
  u64 *Cacc;
  int M, K, N, NL;
  int splitk;
};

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

__device__ __forceinline__ void mma_s8k32(int (&c)[4], uint32_t a0, uint32_t a1,
                                          uint32_t a2, uint32_t a3, uint32_t b0,
                                          uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int NT, int KD, int STAGES> struct Cfg {
  static_assert(NT % 32 == 0 && NT >= 32, "NT: whole n8 tiles per warp");
  static_assert(KD % 64 == 0 && (KD == 128 || KD == 256), "KD in {128, 256}");
  static_assert(STAGES >= 2, "ring depth");
  static constexpr int ROWS = 16 + 2 * NT;
  static constexpr int CHUNKS = KD / 16;
  static constexpr int STAGE_BYTES = ROWS * KD;
  static constexpr int SMEM = STAGES * STAGE_BYTES;
  static_assert((ROWS * CHUNKS) % 128 == 0, "fill: whole chunks per thread");
  static constexpr int PER_THREAD = ROWS * CHUNKS / 128;
  static constexpr int TPW = NT / 32;
  static constexpr int KW = KD / 64;

  static constexpr int MINB = (NT == 32) ? 6 : ((NT == 64) ? 4 : 2);
};

__device__ __forceinline__ int swz(int r, int c) {
  return (c ^ ((r & 1) << 2)) << 4;
}

template <int NT, int KD, int STAGES>
__device__ __forceinline__ void fill_stage(int8_t *st, const Args &A, int col0,
                                           int kk, int tid) {
  using C = Cfg<NT, KD, STAGES>;
#pragma unroll
  for (int j = 0; j < C::PER_THREAD; ++j) {
    const int idx = tid + 128 * j;
    const int r = idx / C::CHUNKS, c = idx - (idx / C::CHUNKS) * C::CHUNKS;
    const int8_t *src;
    if (r < 16) {
      const int u = r >> 3, i = r & 7;
      if (i < A.NL) {
        src = A.A + (long long)(i * A.M + u) * A.K + kk + c * 16;
        cp_async16(st + r * KD + swz(r, c), src);
      }
    } else {
      const int rr = r - 16;
      const int lv = rr / NT, nn = rr - (rr / NT) * NT;
      int n = col0 + nn;
      n = (n < A.N) ? n : (A.N - 1);
      src = A.B + ((long long)lv * A.N + n) * A.K + kk + c * 16;
      cp_async16(st + r * KD + swz(r, c), src);
    }
  }
}

template <int NT, int KD, int STAGES>
__global__ void __launch_bounds__(128, Cfg<NT, KD, STAGES>::MINB)
    dlin_tc_kernel(Args A) {
  using C = Cfg<NT, KD, STAGES>;
  extern __shared__ __align__(128) int8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, q = lane & 3;
  const int col0 = blockIdx.x * NT;
  const int slice = blockIdx.y;

  const int ktiles = (A.K + KD - 1) / KD;
  const int per = (ktiles + A.splitk - 1) / A.splitk;
  const int tile0 = slice * per;
  if (tile0 >= ktiles)
    return;
  const int tile1 = min(tile0 + per, ktiles);
  const int k0 = tile0 * KD;
  const int iters = tile1 - tile0;

  int acc[C::TPW][2][4];
#pragma unroll
  for (int t = 0; t < C::TPW; ++t)
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int r = 0; r < 4; ++r)
        acc[t][j][r] = 0;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < iters)
      fill_stage<NT, KD, STAGES>(smem + s * C::STAGE_BYTES, A, col0,
                                 k0 + s * KD, tid);
    cp_commit();
  }

  int rd = 0;
  int wr = STAGES - 1;
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
    cp_wait<STAGES - 2>();
    __syncthreads();
    {
      const int nf = it + STAGES - 1;
      if (nf < iters)
        fill_stage<NT, KD, STAGES>(smem + wr * C::STAGE_BYTES, A, col0,
                                   k0 + nf * KD, tid);
      cp_commit();
      wr = (wr + 1 == STAGES) ? 0 : wr + 1;
    }
    const int8_t *st = smem + rd * C::STAGE_BYTES;
    rd = (rd + 1 == STAGES) ? 0 : rd + 1;
#pragma unroll
    for (int w = 0; w < C::KW; ++w) {
      const int lane_off = g * KD + swz(g, w * 4 + q);
      const uint4 xa = *(const uint4 *)(st + lane_off);
      const uint4 ya = *(const uint4 *)(st + 8 * KD + lane_off);
#pragma unroll
      for (int t = 0; t < C::TPW; ++t) {
        const int tt = warp * C::TPW + t;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const uint4 b =
              *(const uint4 *)(st + (16 + j * NT + tt * 8) * KD + lane_off);
          mma_s8k32(acc[t][j], xa.x, ya.x, xa.y, ya.y, b.x, b.y);
          mma_s8k32(acc[t][j], xa.z, ya.z, xa.w, ya.w, b.z, b.w);
        }
      }
    }
  }

#pragma unroll
  for (int t = 0; t < C::TPW; ++t) {
    u64 z[2][2];
#pragma unroll
    for (int u = 0; u < 2; ++u)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        u64 v = 0ull;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int sh = g + j;
          if (sh < A.NL)
            v += ((u64)(long long)acc[t][j][2 * u + c]) << (8 * sh);
        }
        z[u][c] = v;
      }

#pragma unroll
    for (int off = 4; off <= 16; off <<= 1) {
#pragma unroll
      for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int c = 0; c < 2; ++c)
          z[u][c] += __shfl_xor_sync(0xffffffffu, z[u][c], off);
    }
    if (g == 0) {
      const int tt = warp * C::TPW + t;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int n = col0 + tt * 8 + 2 * q + c;
        if (n < A.N) {
          if (A.splitk == 1) {
            A.Cacc[n] = z[0][c];
            A.Cacc[(long long)A.N + n] = z[1][c];
          } else {
            atomicAdd(A.Cacc + n, z[0][c]);
            atomicAdd(A.Cacc + (long long)A.N + n, z[1][c]);
          }
        }
      }
    }
  }
}

template <class RNG>
__global__ void dlin_finalize_kernel(GemmS8LimbExactParams p,
                                     unsigned long long *Cacc, int zor) {
  MaskBlock<RNG> mblk;
  const bool pair = (p.ts1_pair != 0 && p.log2_div != 0);
  const long long stride = (long long)p.Mhalf * p.N;
  const long long lanes = pair ? stride : (long long)p.M * p.N;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= lanes)
    return;
  const int n = (int)(idx % p.N);
  const int row = (int)(idx / p.N);

  const bool aperm = pair && p.a_perm != 0;
  const long long src0 =
      aperm ? ((long long)((row / 8) * 16 + (row % 8)) * p.N + n) : idx;
  const long long sstep = aperm ? 8ll * (long long)p.N : stride;
  const unsigned long long cc = (unsigned long long)__ldg(p.cconst + n);
  const unsigned long long sc =
      p.sint ? (unsigned long long)__ldg(p.sint + n) : 1ull;
#ifdef MASKEDML_ENABLE_HW_LOWERING
  if constexpr (std::is_same<RNG, HwFifoStream>::value) {
    auto load_one = [&](long long id) -> long long {
      long long r = (long long)((Cacc[id] + cc) * sc);
      if (zor)
        Cacc[id] = 0ull;
      if (p.pre_add != nullptr)
        r = (long long)((unsigned long long)r +
                        (unsigned long long)__ldg(p.pre_add + id));
      return r;
    };
    long long r0 = load_one(src0);
    long long r1 = pair ? load_one(src0 + sstep) : 0LL;
    if (pair) {
      long long q0, q1;
      ts::ts_biased_pair<HwFifoStream>(mblk, maskedml_ts1_seed(p), (u64)idx,
                                       (u64)r0, (u64)r1, p.log2_div, &q0, &q1);
      r0 = q0;
      r1 = q1;
    }
    auto store_one = [&](long long id, bool share0, long long r) {
      if (p.bias != nullptr && share0)
        r = (long long)((unsigned long long)r +
                        (unsigned long long)__ldg(p.bias + n));
      if (p.res != nullptr)
        r = (long long)((unsigned long long)r +
                        (unsigned long long)p.res[id]);
      p.C[id] = r;
    };
    store_one(idx, pair ? true : (row < p.Mhalf), r0);
    if (pair)
      store_one(idx + stride, false, r1);
    return;
  }
#endif
  long long rr[2];
  const int nk = pair ? 2 : 1;
  for (int k = 0; k < nk; ++k) {
    const long long id = src0 + (long long)k * sstep;
    long long r = (long long)((Cacc[id] + cc) * sc);
    if (zor)
      Cacc[id] = 0ull;
    if (p.pre_add != nullptr)
      r = (long long)((unsigned long long)r +
                      (unsigned long long)__ldg(p.pre_add + id));
    rr[k] = r;
  }
  if (pair) {
    long long q0, q1;
    dlin_ts_biased_pair_opaque<RNG>(mblk, maskedml_ts1_seed(p), (u64)idx,
                                    (u64)rr[0], (u64)rr[1], p.log2_div, &q0,
                                    &q1);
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
                      (unsigned long long)p.res[id]);
    p.C[id] = r;
  }
}

struct DlinMultiArgs {
  const int64_t *A_i64;
  const int8_t *B[3];
  const int64_t *cconst[3];
  const int64_t *bias[3];
  const int64_t *res[3];
  int64_t *C[3];
  u64 *Cacc[3];
  int N[3];
  int tile_off[4];
  u64 seed_ts[3];
  const long long *sd[3];
  long long sbase[3];
  int num_outs;
  int K;
  int per;
  int active_slices;
  int log2_div;
  unsigned int *tile_cnt;
};

template <class RNG, int NT, int KD, int STAGES, int GRAIN>
__global__ void __launch_bounds__(128, (NT == 32 ? 4 : 3))
dlin_direct_lv2_kernel_multi(DlinMultiArgs A) {
  static_assert(NT % 32 == 0 && NT >= 32, "NT multiple of 32");
  constexpr int ROWS_B = 2 * NT;
  constexpr int CHUNKS = KD / 16;
  constexpr int A_STAGE_BYTES = 16 * KD;
  constexpr int B_STAGE_BYTES = ROWS_B * KD;
  constexpr int STAGE_BYTES = A_STAGE_BYTES + B_STAGE_BYTES;
  constexpr int PER_THR_B = (ROWS_B * CHUNKS) / 128;
  constexpr int TPW = NT / 32;
  constexpr int KW = KD / 64;
  constexpr size_t MASK_BYTES =
      ((mask_smem<RNG>::words * sizeof(unsigned int) + 127u) & ~127u);

  MaskBlock<RNG> mblk;
  extern __shared__ __align__(128) int8_t raw_smem[];
  int8_t *smem = raw_smem + MASK_BYTES;
  __shared__ u64 s_fin[2][NT];
  __shared__ int s_is_last;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, q = lane & 3;

  int m = 0;
  if (A.num_outs > 1 && (int)blockIdx.x >= A.tile_off[1])
    m = 1;
  if (A.num_outs > 2 && (int)blockIdx.x >= A.tile_off[2])
    m = 2;
  const int local_bx = (int)blockIdx.x - A.tile_off[m];
  const int col0 = local_bx * NT;
  const int slice = (int)blockIdx.y;
  const int N = A.N[m];
  const int K = A.K;
  const int8_t *B = A.B[m];
  u64 *Cacc = A.Cacc[m];

  const int ktiles = (K + KD - 1) / KD;
  const int tile0 = slice * A.per;
  const int tile1 = min(tile0 + A.per, ktiles);
  const int k0 = tile0 * KD;
  const int iters = tile1 - tile0;

  auto fill_B = [&](int8_t *st, int kk) {
    int8_t *sb = st + A_STAGE_BYTES;
#pragma unroll
    for (int j = 0; j < PER_THR_B; ++j) {
      const int idx = tid + 128 * j;
      const int rr = idx / CHUNKS, c = idx - rr * CHUNKS;
      const int lv = rr / NT, nn = rr - lv * NT;
      int n = col0 + nn;
      if (n >= N)
        n = N - 1;
      const int8_t *src =
          B + ((long long)lv * N + n) * K + kk + c * 16;
      cp_async16(sb + rr * KD + swz(rr + 16, c), src);
    }
  };

  auto unpack_A = [&](int8_t *st, int kk) {
    if (tid < 64) {
      const int u = tid >> 5;
      const int g4 = tid & 31;
      const int k_off = g4 << 2;
      const int64_t *src = A.A_i64 + (long long)u * K + kk + k_off;
      const uint4 qa = *reinterpret_cast<const uint4 *>(src);
      const uint4 qb = *reinterpret_cast<const uint4 *>(src + 2);
      uint32_t l[8];
      dlin_unpack4_u64_to_8limbs(qa, qb, l[0], l[1], l[2], l[3], l[4], l[5],
                                 l[6], l[7]);
      const int c16 = k_off >> 4;
      const int in16 = k_off & 15;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = (u << 3) + i;
        *reinterpret_cast<uint32_t *>(st + r * KD + swz(r, c16) + in16) =
            l[i] ^ 0x80808080u;
      }
    }
  };

  int acc[TPW][2][4];
#pragma unroll
  for (int t = 0; t < TPW; ++t)
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int r = 0; r < 4; ++r)
        acc[t][j][r] = 0;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < iters) {
      fill_B(smem + s * STAGE_BYTES, k0 + s * KD);
      unpack_A(smem + s * STAGE_BYTES, k0 + s * KD);
    }
    cp_commit();
  }

  int rd = 0;
  int wr = STAGES - 1;
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
    cp_wait<STAGES - 2>();
    __syncthreads();
    const int nf = it + STAGES - 1;
    if (nf < iters) {
      fill_B(smem + wr * STAGE_BYTES, k0 + nf * KD);
      unpack_A(smem + wr * STAGE_BYTES, k0 + nf * KD);
    }
    cp_commit();
    wr = (wr + 1 == STAGES) ? 0 : wr + 1;

    const int8_t *st = smem + rd * STAGE_BYTES;
    const int8_t *sb = st + A_STAGE_BYTES;
    rd = (rd + 1 == STAGES) ? 0 : rd + 1;
#pragma unroll
    for (int w = 0; w < KW; ++w) {
      const int lane_off = g * KD + swz(g, w * 4 + q);
      const uint4 xa = *(const uint4 *)(st + lane_off);
      const uint4 ya = *(const uint4 *)(st + 8 * KD + lane_off);
#pragma unroll
      for (int t = 0; t < TPW; ++t) {
        const int tt = warp * TPW + t;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const uint4 b =
              *(const uint4 *)(sb + (j * NT + tt * 8) * KD + lane_off);
          mma_s8k32(acc[t][j], xa.x, ya.x, xa.y, ya.y, b.x, b.y);
          mma_s8k32(acc[t][j], xa.z, ya.z, xa.w, ya.w, b.z, b.w);
        }
      }
    }
  }
  cp_wait<0>();

#pragma unroll
  for (int t = 0; t < TPW; ++t) {
    u64 z[2][2];
#pragma unroll
    for (int u = 0; u < 2; ++u)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        u64 v = 0ULL;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int sh = g + j;
          if (sh < 8)
            v += ((u64)(long long)acc[t][j][2 * u + c]) << (8 * sh);
        }
        z[u][c] = v;
      }
#pragma unroll
    for (int off = 4; off <= 16; off <<= 1)
#pragma unroll
      for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int c = 0; c < 2; ++c)
          z[u][c] += __shfl_xor_sync(0xffffffffu, z[u][c], off);
    if (g == 0) {
      const int tt = warp * TPW + t;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int local_n = tt * 8 + 2 * q + c;
        const int n = col0 + local_n;
        if (n < N) {
          if (A.active_slices == 1) {
            s_fin[0][local_n] = z[0][c];
            s_fin[1][local_n] = z[1][c];
          } else {
            atomicAdd(Cacc + n, z[0][c]);
            atomicAdd(Cacc + (long long)N + n, z[1][c]);
          }
        }
      }
    }
  }

  if (A.active_slices == 1) {
    __syncthreads();
  } else {
    __syncthreads();
    __threadfence();
    if (tid == 0) {
      const unsigned int prev = atomicAdd(&A.tile_cnt[blockIdx.x], 1u);
      const int last = ((int)prev + 1 == A.active_slices) ? 1 : 0;
      if (last)
        A.tile_cnt[blockIdx.x] = 0u;
      s_is_last = last;
    }
    __syncthreads();
    if (!s_is_last)
      return;
  }

  if (tid < (NT >> 2)) {
    const int local_c0 = tid << 2;
    const int gcol = col0 + local_c0;
    if (gcol < N) {
      u64 c0[4], c1[4], cc[4];
      if (A.active_slices == 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          c0[i] = s_fin[0][local_c0 + i];
          c1[i] = s_fin[1][local_c0 + i];
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          c0[i] = atomicExch(Cacc + gcol + i, 0ULL);
          c1[i] = atomicExch(Cacc + (long long)N + gcol + i, 0ULL);
        }
      }
      const int64_t *cc_ptr = A.cconst[m];
      dlin_load2_i64(cc_ptr + gcol, cc[0], cc[1]);
      dlin_load2_i64(cc_ptr + gcol + 2, cc[2], cc[3]);

      u64 r0[4] = {c0[0] + cc[0], c0[1] + cc[1], c0[2] + cc[2], c0[3] + cc[3]};
      u64 r1[4] = {c1[0] + cc[0], c1[1] + cc[1], c1[2] + cc[2], c1[3] + cc[3]};

      const u64 seed_ts =
          A.sd[m] ? (u64)A.sd[m][A.sbase[m]] : A.seed_ts[m];
      dlin_ts1_group4<RNG>(mblk, seed_ts, gcol, r0, r1, A.log2_div);

      const int64_t *bias = A.bias[m];
      if (bias) {
        u64 b0, b1, b2, b3;
        dlin_load2_i64(bias + gcol, b0, b1);
        dlin_load2_i64(bias + gcol + 2, b2, b3);
        r0[0] += b0;
        r0[1] += b1;
        r0[2] += b2;
        r0[3] += b3;
      }
      const int64_t *res = A.res[m];
      if (res) {
        u64 rv0, rv1, rv2, rv3;
        dlin_load2_i64(res + gcol, rv0, rv1);
        dlin_load2_i64(res + gcol + 2, rv2, rv3);
        r0[0] += rv0;
        r0[1] += rv1;
        r0[2] += rv2;
        r0[3] += rv3;
        dlin_load2_i64(res + (long long)N + gcol, rv0, rv1);
        dlin_load2_i64(res + (long long)N + gcol + 2, rv2, rv3);
        r1[0] += rv0;
        r1[1] += rv1;
        r1[2] += rv2;
        r1[3] += rv3;
      }

      int64_t *C = A.C[m];
      dlin_store2_i64(C + gcol, r0[0], r0[1]);
      dlin_store2_i64(C + gcol + 2, r0[2], r0[3]);
      dlin_store2_i64(C + (long long)N + gcol, r1[0], r1[1]);
      dlin_store2_i64(C + (long long)N + gcol + 2, r1[2], r1[3]);
    }
  }
}

struct DlinLv3FusedArgs {
  const int64_t *A_i64;
  const int8_t *A_i8;
  const int8_t *B;
  const int64_t *cconst;
  const int64_t *bias;
  const int64_t *res;
  const int64_t *cmap;
  int64_t *C;
  u64 *Cacc;
  unsigned int *tile_cnt;
  int K, N, NL, n_valid;
  long long ldc;
  int per, active_slices;
  int log2_div, do_ts;
  u64 seed_ts;
  const long long *sd;
  long long sbase;
};

template <class RNG> struct dlin_scatter_grain { static const int value = 5; };
template <> struct dlin_scatter_grain<maskedml_aes::AesStream> { static const int value = 1; };
template <int G, bool R> struct dlin_scatter_grain<maskedml_chacha::ChaChaStreamG<G, R>> { static const int value = 1; };

template <class RNG, class Take>
__device__ __forceinline__ void
dlin_scatter_group4(const MaskBlock<RNG> &mblk, const DlinLv3FusedArgs &A, int gcol, Take take) {
  int n[4];
  long long col[4];
  u64 r0[4], r1[4], cc[4], b[4], q0[4], q1[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    n[i] = min(gcol + i, A.n_valid - 1);
    col[i] = (long long)n[i];
  }
  if (A.cmap) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      col[i] = (long long)__ldg(A.cmap + n[i]);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
    cc[i] = (u64)__ldg(A.cconst + n[i]);
  const u64 seed_ts = A.sd ? (u64)__ldg(A.sd + A.sbase) : A.seed_ts;
  take(r0, r1);
  if (gcol >= A.n_valid)
    return;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    b[i] = A.bias ? (u64)__ldg(A.bias + col[i]) : 0ULL;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    q0[i] = A.res ? (u64)A.res[col[i]] : 0ULL;
    q1[i] = A.res ? (u64)A.res[A.ldc + col[i]] : 0ULL;
  }
  RNG st;
  mask_init(&st, mblk, seed_ts, (u64)(gcol >> 2), 0);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    u64 t0, t1;
    ts::ts1_biased_st(&st, r0[i] + cc[i], r1[i] + cc[i], A.log2_div, &t0, &t1);
    r0[i] = t0;
    r1[i] = t1;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    r0[i] += b[i];
    r0[i] += q0[i];
    r1[i] += q1[i];
    if (gcol + i < A.n_valid) {
      A.C[col[i]] = (int64_t)r0[i];
      A.C[A.ldc + col[i]] = (int64_t)r1[i];
    }
  }
}

template <class RNG, int NT_TILE, int STAGES, bool DIRECT_A, int GRAIN>
__global__ void __launch_bounds__(128, (NT_TILE == 8 ? 4 : 3))
dlin_tc_lv3_warpk_fused_kernel(DlinLv3FusedArgs A) {
  static_assert(NT_TILE == 8 || NT_TILE == 16, "NT_TILE in {8, 16}");
  constexpr int KD = 128;
  constexpr int CHUNKS = KD / 16;
  constexpr int ROWS_B = 3 * NT_TILE;
  constexpr int A_STAGE_BYTES = 16 * KD;
  constexpr int B_STAGE_BYTES = ROWS_B * KD;
  constexpr int STAGE_BYTES = A_STAGE_BYTES + B_STAGE_BYTES;
  constexpr int B_CHUNKS = ROWS_B * CHUNKS;
  constexpr int TPW = NT_TILE / 8;
  constexpr size_t MASK_BYTES =
      ((mask_smem<RNG>::words * sizeof(unsigned int) + 127u) & ~127u);

  MaskBlock<RNG> mblk;
  extern __shared__ __align__(128) int8_t raw_smem[];
  int8_t *smem = raw_smem + MASK_BYTES;
  __shared__ u64 wred[4][2][NT_TILE];
  __shared__ int s_is_last;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, q = lane & 3;
  const int col0 = (int)blockIdx.x * NT_TILE;
  const int slice = (int)blockIdx.y;
  const int K = A.K, N = A.N, NL = A.NL;

  const int ktiles = (K + KD - 1) / KD;
  const int tile0 = slice * A.per;
  const int tile1 = min(tile0 + A.per, ktiles);
  const int k0 = tile0 * KD;
  const int iters = tile1 - tile0;

  auto fill_B = [&](int8_t *st, int kk) {
    int8_t *sb = st + A_STAGE_BYTES;
#pragma unroll
    for (int idx = tid; idx < B_CHUNKS; idx += 128) {
      const int rr = idx >> 3;
      const int c = idx & 7;
      const int lv = rr / NT_TILE;
      const int nn = rr - lv * NT_TILE;
      int n = col0 + nn;
      if (n >= N)
        n = N - 1;
      const int8_t *src = A.B + ((long long)lv * N + n) * K + kk + c * 16;
      cp_async16(sb + rr * KD + swz(rr, c), src);
    }
  };

  auto fill_A = [&](int8_t *st, int kk) {
    if constexpr (DIRECT_A) {
      if (tid < 64) {
        const int u = tid >> 5;
        const int g4 = tid & 31;
        const int k_off = g4 << 2;
        const int64_t *src = A.A_i64 + (long long)u * K + kk + k_off;
        const uint4 qa = *reinterpret_cast<const uint4 *>(src);
        const uint4 qb = *reinterpret_cast<const uint4 *>(src + 2);
        uint32_t l[8];
        dlin_unpack4_u64_to_8limbs(qa, qb, l[0], l[1], l[2], l[3], l[4], l[5],
                                   l[6], l[7]);
        const int c16 = k_off >> 4;
        const int in16 = k_off & 15;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int r = (u << 3) + i;
          *reinterpret_cast<uint32_t *>(st + r * KD + swz(r, c16) + in16) =
              l[i] ^ 0x80808080u;
        }
      }
    } else {
      const int r = tid >> 3;
      const int c = tid & 7;
      const int u = r >> 3;
      const int i = r & 7;
      if (i < NL) {
        const int8_t *src = A.A_i8 + ((long long)i * 2 + u) * K + kk + c * 16;
        cp_async16(st + r * KD + swz(r, c), src);
      }
    }
  };

  int acc[TPW][3][4];
#pragma unroll
  for (int t = 0; t < TPW; ++t)
#pragma unroll
    for (int j = 0; j < 3; ++j)
#pragma unroll
      for (int r = 0; r < 4; ++r)
        acc[t][j][r] = 0;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < iters) {
      fill_B(smem + s * STAGE_BYTES, k0 + s * KD);
      fill_A(smem + s * STAGE_BYTES, k0 + s * KD);
    }
    cp_commit();
  }

  int rd = 0;
  int wr = STAGES - 1;
  const int c16_lane = (warp << 1) + (q >> 1);
  const int in16_lane = (q & 1) << 3;
  const int lane_off = g * KD + swz(g, c16_lane) + in16_lane;

#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
    cp_wait<STAGES - 2>();
    __syncthreads();
    const int nf = it + STAGES - 1;
    if (nf < iters) {
      fill_B(smem + wr * STAGE_BYTES, k0 + nf * KD);
      fill_A(smem + wr * STAGE_BYTES, k0 + nf * KD);
    }
    cp_commit();
    wr = (wr + 1 == STAGES) ? 0 : wr + 1;

    const int8_t *st = smem + rd * STAGE_BYTES;
    const int8_t *sb = st + A_STAGE_BYTES;
    rd = (rd + 1 == STAGES) ? 0 : rd + 1;

    const uint2 xa = *reinterpret_cast<const uint2 *>(st + lane_off);
    const uint2 ya = *reinterpret_cast<const uint2 *>(st + 8 * KD + lane_off);
#pragma unroll
    for (int t = 0; t < TPW; ++t) {
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const uint2 b = *reinterpret_cast<const uint2 *>(
            sb + (j * NT_TILE + t * 8) * KD + lane_off);
        mma_s8k32(acc[t][j], xa.x, ya.x, xa.y, ya.y, b.x, b.y);
      }
    }
  }
  cp_wait<0>();

#pragma unroll
  for (int t = 0; t < TPW; ++t) {
    u64 z[2][2];
#pragma unroll
    for (int u = 0; u < 2; ++u)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        u64 v = 0ULL;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          const int sh = g + j;
          if (sh < NL)
            v += ((u64)(long long)acc[t][j][2 * u + c]) << (8 * sh);
        }
        z[u][c] = v;
      }
#pragma unroll
    for (int off = 4; off <= 16; off <<= 1)
#pragma unroll
      for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int c = 0; c < 2; ++c)
          z[u][c] += __shfl_xor_sync(0xffffffffu, z[u][c], off);
    if (g == 0) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int col_local = t * 8 + 2 * q + c;
        wred[warp][0][col_local] = z[0][c];
        wred[warp][1][col_local] = z[1][c];
      }
    }
  }
  __syncthreads();

  if (A.active_slices > 1) {
    if (tid < NT_TILE) {
      const int n = col0 + tid;
      if (n < N) {
        const u64 s0 = wred[0][0][tid] + wred[1][0][tid] + wred[2][0][tid] +
                       wred[3][0][tid];
        const u64 s1 = wred[0][1][tid] + wred[1][1][tid] + wred[2][1][tid] +
                       wred[3][1][tid];
        atomicAdd(A.Cacc + n, s0);
        atomicAdd(A.Cacc + (long long)N + n, s1);
      }
    }
    __syncthreads();
    __threadfence();
    if (tid == 0) {
      const unsigned int prev = atomicAdd(&A.tile_cnt[blockIdx.x], 1u);
      const int last = ((int)prev + 1 == A.active_slices) ? 1 : 0;
      if (last)
        A.tile_cnt[blockIdx.x] = 0u;
      s_is_last = last;
    }
    __syncthreads();
    if (!s_is_last)
      return;
  }

  if constexpr (GRAIN == 5) {
    if (tid < (NT_TILE >> 2)) {
      const int lc0 = tid << 2;
      const int gcol = col0 + lc0;
      if (gcol < N) {
        dlin_scatter_group4<RNG>(mblk, A, gcol, [&](u64 (&r0)[4], u64 (&r1)[4]) {
        if (A.active_slices == 1) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            r0[i] = (gcol + i < N) ? (wred[0][0][lc0 + i] +
                      wred[1][0][lc0 + i] +
                      wred[2][0][lc0 + i] +
                      wred[3][0][lc0 + i]) : 0ULL;
            r1[i] = (gcol + i < N) ? (wred[0][1][lc0 + i] +
                      wred[1][1][lc0 + i] +
                      wred[2][1][lc0 + i] +
                      wred[3][1][lc0 + i]) : 0ULL;
          }
        } else if (gcol + 3 < N) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            r0[i] = atomicExch(A.Cacc + gcol + i, 0ULL);
            r1[i] = atomicExch(A.Cacc + (long long)N + gcol + i, 0ULL);
          }
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const bool in = gcol + i < N;
            r0[i] = in ? atomicExch(A.Cacc + gcol + i, 0ULL) : 0ULL;
            r1[i] = in ? atomicExch(A.Cacc + (long long)N + gcol + i, 0ULL) : 0ULL;
          }
        }
        });
      }
    }
  } else {
    if (tid < NT_TILE) {
      const int n = col0 + tid;
      if (n < N) {
        u64 c0, c1;
        if (A.active_slices == 1) {
          c0 = wred[0][0][tid] + wred[1][0][tid] + wred[2][0][tid] +
               wred[3][0][tid];
          c1 = wred[0][1][tid] + wred[1][1][tid] + wred[2][1][tid] +
               wred[3][1][tid];
        } else {
          c0 = atomicExch(A.Cacc + n, 0ULL);
          c1 = atomicExch(A.Cacc + (long long)N + n, 0ULL);
        }
        if (n >= A.n_valid)
          return;
        const u64 cc = (u64)__ldg(A.cconst + n);
        u64 r0 = c0 + cc;
        u64 r1 = c1 + cc;
        if constexpr (!mask_is_nodraw<RNG>::value) {
          if (A.do_ts && A.log2_div > 0) {
            const u64 seed_ts = A.sd ? (u64)A.sd[A.sbase] : A.seed_ts;
            RNG st;
            mask_init(&st, mblk, seed_ts, (u64)n, 0);
            u64 q0, q1;
            dlin_ts_biased_opaque(&st, r0, r1, A.log2_div, &q0, &q1);
            r0 = q0;
            r1 = q1;
          }
        }
        const long long col = A.cmap ? (long long)__ldg(A.cmap + n) : (long long)n;
        if (A.bias)
          r0 += (u64)__ldg(A.bias + col);
        if (A.res) {
          r0 += (u64)A.res[col];
          r1 += (u64)A.res[A.ldc + col];
        }
        A.C[col] = (int64_t)r0;
        A.C[A.ldc + col] = (int64_t)r1;
      }
    }
  }
}

template <class RNG, int NT, int STAGES, bool DIRECT_A, int GRAIN>
__global__ void __launch_bounds__(128, 3)
dlin_tc_lv3_warpn_fused_kernel(DlinLv3FusedArgs A) {
  static_assert(NT % 32 == 0, "NT multiple of 32");
  constexpr int KD = 128;
  constexpr int CHUNKS = KD / 16;
  constexpr int ROWS_B = 3 * NT;
  constexpr int A_STAGE_BYTES = 16 * KD;
  constexpr int B_STAGE_BYTES = ROWS_B * KD;
  constexpr int STAGE_BYTES = A_STAGE_BYTES + B_STAGE_BYTES;
  constexpr int PER_THR_B = (ROWS_B * CHUNKS) / 128;
  constexpr int TPW = NT / 32;
  constexpr int KW = KD / 64;
  constexpr size_t MASK_BYTES =
      ((mask_smem<RNG>::words * sizeof(unsigned int) + 127u) & ~127u);

  MaskBlock<RNG> mblk;
  extern __shared__ __align__(128) int8_t raw_smem[];
  int8_t *smem = raw_smem + MASK_BYTES;
  __shared__ u64 s_fin[2][NT];
  __shared__ int s_is_last;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, q = lane & 3;
  const int col0 = (int)blockIdx.x * NT;
  const int slice = (int)blockIdx.y;
  const int K = A.K, N = A.N, NL = A.NL;

  const int ktiles = (K + KD - 1) / KD;
  const int tile0 = slice * A.per;
  const int tile1 = min(tile0 + A.per, ktiles);
  const int k0 = tile0 * KD;
  const int iters = tile1 - tile0;

  auto fill_B = [&](int8_t *st, int kk) {
    int8_t *sb = st + A_STAGE_BYTES;
#pragma unroll
    for (int j = 0; j < PER_THR_B; ++j) {
      const int idx = tid + 128 * j;
      const int rr = idx / CHUNKS, c = idx - rr * CHUNKS;
      const int lv = rr / NT, nn = rr - lv * NT;
      int n = col0 + nn;
      if (n >= N)
        n = N - 1;
      const int8_t *src = A.B + ((long long)lv * N + n) * K + kk + c * 16;
      cp_async16(sb + rr * KD + swz(rr, c), src);
    }
  };

  auto fill_A = [&](int8_t *st, int kk) {
    if (tid < 64) {
      const int u = tid >> 5;
      const int g4 = tid & 31;
      const int k_off = g4 << 2;
      const int64_t *src = A.A_i64 + (long long)u * K + kk + k_off;
      const uint4 qa = *reinterpret_cast<const uint4 *>(src);
      const uint4 qb = *reinterpret_cast<const uint4 *>(src + 2);
      uint32_t l[8];
      dlin_unpack4_u64_to_8limbs(qa, qb, l[0], l[1], l[2], l[3], l[4], l[5],
                                 l[6], l[7]);
      const int c16 = k_off >> 4;
      const int in16 = k_off & 15;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = (u << 3) + i;
        *reinterpret_cast<uint32_t *>(st + r * KD + swz(r, c16) + in16) =
            l[i] ^ 0x80808080u;
      }
    }
  };

  int acc[TPW][3][4];
#pragma unroll
  for (int t = 0; t < TPW; ++t)
#pragma unroll
    for (int j = 0; j < 3; ++j)
#pragma unroll
      for (int r = 0; r < 4; ++r)
        acc[t][j][r] = 0;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < iters) {
      fill_B(smem + s * STAGE_BYTES, k0 + s * KD);
      fill_A(smem + s * STAGE_BYTES, k0 + s * KD);
    }
    cp_commit();
  }

  int rd = 0;
  int wr = STAGES - 1;
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
    cp_wait<STAGES - 2>();
    __syncthreads();
    const int nf = it + STAGES - 1;
    if (nf < iters) {
      fill_B(smem + wr * STAGE_BYTES, k0 + nf * KD);
      fill_A(smem + wr * STAGE_BYTES, k0 + nf * KD);
    }
    cp_commit();
    wr = (wr + 1 == STAGES) ? 0 : wr + 1;

    const int8_t *st = smem + rd * STAGE_BYTES;
    const int8_t *sb = st + A_STAGE_BYTES;
    rd = (rd + 1 == STAGES) ? 0 : rd + 1;
#pragma unroll
    for (int w = 0; w < KW; ++w) {
      const int lane_off = g * KD + swz(g, w * 4 + q);
      const uint4 xa = *(const uint4 *)(st + lane_off);
      const uint4 ya = *(const uint4 *)(st + 8 * KD + lane_off);
#pragma unroll
      for (int t = 0; t < TPW; ++t) {
        const int tt = warp * TPW + t;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          const uint4 b =
              *(const uint4 *)(sb + (j * NT + tt * 8) * KD + lane_off);
          mma_s8k32(acc[t][j], xa.x, ya.x, xa.y, ya.y, b.x, b.y);
          mma_s8k32(acc[t][j], xa.z, ya.z, xa.w, ya.w, b.z, b.w);
        }
      }
    }
  }
  cp_wait<0>();

#pragma unroll
  for (int t = 0; t < TPW; ++t) {
    u64 z[2][2];
#pragma unroll
    for (int u = 0; u < 2; ++u)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        u64 v = 0ULL;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          const int sh = g + j;
          if (sh < NL)
            v += ((u64)(long long)acc[t][j][2 * u + c]) << (8 * sh);
        }
        z[u][c] = v;
      }
#pragma unroll
    for (int off = 4; off <= 16; off <<= 1)
#pragma unroll
      for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int c = 0; c < 2; ++c)
          z[u][c] += __shfl_xor_sync(0xffffffffu, z[u][c], off);
    if (g == 0) {
      const int tt = warp * TPW + t;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int local_n = tt * 8 + 2 * q + c;
        const int n = col0 + local_n;
        if (n < N) {
          if (A.active_slices == 1) {
            s_fin[0][local_n] = z[0][c];
            s_fin[1][local_n] = z[1][c];
          } else {
            atomicAdd(A.Cacc + n, z[0][c]);
            atomicAdd(A.Cacc + (long long)N + n, z[1][c]);
          }
        }
      }
    }
  }

  if (A.active_slices == 1) {
    __syncthreads();
  } else {
    __syncthreads();
    __threadfence();
    if (tid == 0) {
      const unsigned int prev = atomicAdd(&A.tile_cnt[blockIdx.x], 1u);
      const int last = ((int)prev + 1 == A.active_slices) ? 1 : 0;
      if (last)
        A.tile_cnt[blockIdx.x] = 0u;
      s_is_last = last;
    }
    __syncthreads();
    if (!s_is_last)
      return;
  }

  if constexpr (GRAIN == 5) {
    if (tid < (NT >> 2)) {
      const int lc0 = tid << 2;
      const int gcol = col0 + lc0;
      if (gcol < N) {
        dlin_scatter_group4<RNG>(mblk, A, gcol, [&](u64 (&r0)[4], u64 (&r1)[4]) {
        if (A.active_slices == 1) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            r0[i] = (gcol + i < N) ? (s_fin[0][lc0 + i]) : 0ULL;
            r1[i] = (gcol + i < N) ? (s_fin[1][lc0 + i]) : 0ULL;
          }
        } else if (gcol + 3 < N) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            r0[i] = atomicExch(A.Cacc + gcol + i, 0ULL);
            r1[i] = atomicExch(A.Cacc + (long long)N + gcol + i, 0ULL);
          }
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const bool in = gcol + i < N;
            r0[i] = in ? atomicExch(A.Cacc + gcol + i, 0ULL) : 0ULL;
            r1[i] = in ? atomicExch(A.Cacc + (long long)N + gcol + i, 0ULL) : 0ULL;
          }
        }
        });
      }
    }
  } else if constexpr (GRAIN > 1) {
    if (tid < (NT >> 2)) {
      const int lc0 = tid << 2;
      const int gcol = col0 + lc0;
      if (gcol < N) {
        u64 c0[4], c1[4], cc[4];
        if (A.active_slices == 1) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            c0[i] = s_fin[0][lc0 + i];
            c1[i] = s_fin[1][lc0 + i];
          }
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            c0[i] = atomicExch(A.Cacc + gcol + i, 0ULL);
            c1[i] = atomicExch(A.Cacc + (long long)N + gcol + i, 0ULL);
          }
        }
        dlin_load2_i64(A.cconst + gcol, cc[0], cc[1]);
        dlin_load2_i64(A.cconst + gcol + 2, cc[2], cc[3]);
        u64 r0[4] = {c0[0] + cc[0], c0[1] + cc[1], c0[2] + cc[2], c0[3] + cc[3]};
        u64 r1[4] = {c1[0] + cc[0], c1[1] + cc[1], c1[2] + cc[2], c1[3] + cc[3]};
        const u64 seed_ts = A.sd ? (u64)A.sd[A.sbase] : A.seed_ts;
        dlin_ts1_group4<RNG>(mblk, seed_ts, gcol, r0, r1, A.log2_div);
        if (A.bias) {
          u64 b0, b1, b2, b3;
          dlin_load2_i64(A.bias + gcol, b0, b1);
          dlin_load2_i64(A.bias + gcol + 2, b2, b3);
          r0[0] += b0; r0[1] += b1; r0[2] += b2; r0[3] += b3;
        }
        if (A.res) {
          u64 rv0, rv1, rv2, rv3;
          dlin_load2_i64(A.res + gcol, rv0, rv1);
          dlin_load2_i64(A.res + gcol + 2, rv2, rv3);
          r0[0] += rv0; r0[1] += rv1; r0[2] += rv2; r0[3] += rv3;
          dlin_load2_i64(A.res + (long long)N + gcol, rv0, rv1);
          dlin_load2_i64(A.res + (long long)N + gcol + 2, rv2, rv3);
          r1[0] += rv0; r1[1] += rv1; r1[2] += rv2; r1[3] += rv3;
        }
        dlin_store2_i64(A.C + gcol, r0[0], r0[1]);
        dlin_store2_i64(A.C + gcol + 2, r0[2], r0[3]);
        dlin_store2_i64(A.C + (long long)N + gcol, r1[0], r1[1]);
        dlin_store2_i64(A.C + (long long)N + gcol + 2, r1[2], r1[3]);
      }
    }
  } else {
    if (tid < NT) {
      const int n = col0 + tid;
      if (n < N) {
        u64 c0, c1;
        if (A.active_slices == 1) {
          c0 = s_fin[0][tid];
          c1 = s_fin[1][tid];
        } else {
          c0 = atomicExch(A.Cacc + n, 0ULL);
          c1 = atomicExch(A.Cacc + (long long)N + n, 0ULL);
        }
        if (n >= A.n_valid)
          return;
        const u64 cc = (u64)__ldg(A.cconst + n);
        u64 r0 = c0 + cc;
        u64 r1 = c1 + cc;
        if constexpr (!mask_is_nodraw<RNG>::value) {
          if (A.do_ts && A.log2_div > 0) {
            const u64 seed_ts = A.sd ? (u64)A.sd[A.sbase] : A.seed_ts;
            RNG st;
            mask_init(&st, mblk, seed_ts, (u64)n, 0);
            u64 q0, q1;
            dlin_ts_biased_opaque(&st, r0, r1, A.log2_div, &q0, &q1);
            r0 = q0;
            r1 = q1;
          }
        }
        const long long col = A.cmap ? (long long)__ldg(A.cmap + n) : (long long)n;
        if (A.bias)
          r0 += (u64)__ldg(A.bias + col);
        if (A.res) {
          r0 += (u64)A.res[col];
          r1 += (u64)A.res[A.ldc + col];
        }
        A.C[col] = (int64_t)r0;
        A.C[A.ldc + col] = (int64_t)r1;
      }
    }
  }
}

} // namespace dlin

static unsigned long long *g_dlin_scratch = nullptr;
static size_t g_dlin_cap = 0;
static unsigned int *g_dlin_counters = nullptr;
static size_t g_dlin_cnt_cap = 0;

static const size_t kDlinScratchMinElems = (size_t)2 * 262144;
static const size_t kDlinCountersMin = 8192;

static unsigned long long *dlin_scratch(size_t elems, cudaStream_t stream) {
  if (elems > g_dlin_cap) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    const cudaError_t qe = cudaStreamIsCapturing(stream, &cs);
    if (qe != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
      (void)cudaGetLastError();
      return nullptr;
    }
    const size_t want =
        elems > kDlinScratchMinElems ? elems : kDlinScratchMinElems;
    cudaFree(g_dlin_scratch);
    g_dlin_scratch = nullptr;
    g_dlin_cap = 0;
    if (cudaMalloc(&g_dlin_scratch, want * sizeof(unsigned long long)) != cudaSuccess)
      throw std::runtime_error("linear layer: not enough GPU memory for the partial sums");
    g_dlin_cap = want;
    cudaMemsetAsync(g_dlin_scratch, 0, g_dlin_cap * sizeof(unsigned long long),
                    stream);
  }
  return g_dlin_scratch;
}

static unsigned int *dlin_counters(size_t tiles, cudaStream_t stream) {
  if (tiles > g_dlin_cnt_cap) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    const cudaError_t qe = cudaStreamIsCapturing(stream, &cs);
    if (qe != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
      (void)cudaGetLastError();
      return nullptr;
    }
    const size_t want = tiles > kDlinCountersMin ? tiles : kDlinCountersMin;
    cudaFree(g_dlin_counters);
    g_dlin_counters = nullptr;
    g_dlin_cnt_cap = 0;
    if (cudaMalloc(&g_dlin_counters, want * sizeof(unsigned int)) != cudaSuccess)
      throw std::runtime_error("linear layer: not enough GPU memory for the counters");
    g_dlin_cnt_cap = want;
    cudaMemsetAsync(g_dlin_counters, 0, g_dlin_cnt_cap * sizeof(unsigned int),
                    stream);
  }
  return g_dlin_counters;
}

size_t dlin_scratch_capacity() { return g_dlin_cap; }

static int dlin_rule_splitk(int K, int N, int NT, int KD) {
  const int tiles = (N + NT - 1) / NT;
  const int ktiles = (K + KD - 1) / KD;
  int sk = 1;
  while (tiles * sk < 512) {
    const int nsk = sk * 2;
    const int per = (ktiles + nsk - 1) / nsk;
    if (per * KD < 4 * KD)
      break;
    if (nsk > ktiles)
      break;
    sk = nsk;
  }
  return sk;
}

int dlin_tc_launch(const int8_t *A, const int8_t *B,
                   GemmS8LimbExactParams p, cudaStream_t stream) {
  if (p.K % 128 != 0 || p.N % 8 != 0 || p.K <= 0 || p.N <= 0 || p.N > 5120)
    return 0;
  if (((uintptr_t)A & 15) != 0 || ((uintptr_t)B & 15) != 0)
    return 0;
  constexpr int NT = 32, KD = 128, STAGES = 4;
  int SK = dlin_rule_splitk(p.K, p.N, NT, KD);
  const size_t elems = (size_t)p.M * p.N;
  unsigned long long *Cacc = dlin_scratch(elems, stream);
  if (Cacc == nullptr)
    return -1;
  dlin::Args a{A, B, Cacc, p.M, p.K, p.N, p.NL, SK};
  constexpr int SMEM = dlin::Cfg<NT, KD, STAGES>::SMEM;
  dim3 grid((unsigned)((a.N + NT - 1) / NT), (unsigned)a.splitk, 1);
  dlin::dlin_tc_kernel<NT, KD, STAGES><<<grid, 128, SMEM, stream>>>(a);
  const int fthreads = 256;
  const bool do_pair = (p.ts1_pair != 0 && p.log2_div != 0);
  const size_t felems = do_pair ? (size_t)p.Mhalf * p.N : elems;
  const int fblocks = (int)((felems + fthreads - 1) / fthreads);
  if (!do_pair) {
    dlin::dlin_finalize_kernel<NoDrawStream>
        <<<fblocks, fthreads, 0, stream>>>(p, Cacc, 1);
  } else {
    MASKEDML_MASK_DISPATCH(MASKEDML_MASK_LAUNCH(
        dlin::dlin_finalize_kernel, RNGSEL, fblocks, fthreads, stream, p, Cacc, 1));
  }
  return 1;
}

template <class RNG, int NT>
static void dlin_direct_go(const dlin::DlinMultiArgs &a, cudaStream_t stream) {
  constexpr int KD = 128, STAGES = 4;
  constexpr size_t MASK_BYTES =
      ((mask_smem<RNG>::words * sizeof(unsigned int) + 127u) & ~127u);
  constexpr int SMEM =
      STAGES * (16 + 2 * NT) * KD + (int)MASK_BYTES;
  static bool attr = false;
  if (!attr && SMEM > 48 * 1024) {
    cudaFuncSetAttribute(
        dlin::dlin_direct_lv2_kernel_multi<RNG, NT, KD, STAGES, 4>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    attr = true;
  }
  dim3 grid((unsigned)a.tile_off[a.num_outs], (unsigned)a.active_slices, 1u);
  dlin::dlin_direct_lv2_kernel_multi<RNG, NT, KD, STAGES, 4>
      <<<grid, 128, SMEM, stream>>>(a);
}

// Two limb levels
int dlin_direct_lv2_launch(const int64_t *A_i64, const int8_t *B,
                           const int64_t *cconst, int64_t *C,
                           const int64_t *bias, const int64_t *res, int K,
                           int N, int log2_div, unsigned long long seed_ts,
                           const long long *sd, long long sbase,
                           cudaStream_t stream) {
  if (K <= 0 || (K & 127) != 0 || N <= 0 || (N & 7) != 0 ||
      ((uintptr_t)A_i64 & 15) != 0 || ((uintptr_t)B & 15) != 0)
    return 0;
  if (!dlin::dlin_one_word_ok(log2_div))
    return 0;
  const int nt = (N <= 5120) ? 32 : 64;
  dlin::DlinMultiArgs a{};
  a.A_i64 = A_i64;
  a.num_outs = 1;
  a.K = K;
  a.log2_div = log2_div;
  a.B[0] = B;
  a.cconst[0] = cconst;
  a.bias[0] = bias;
  a.res[0] = res;
  a.C[0] = C;
  a.N[0] = N;
  a.seed_ts[0] = seed_ts;
  a.sd[0] = sd;
  a.sbase[0] = sbase;
  a.tile_off[1] = (N + nt - 1) / nt;
  const int ktiles = K / 128;
  const int sk = dlin_rule_splitk(K, N, nt, 128);
  a.per = (ktiles + sk - 1) / sk;
  a.active_slices = (ktiles + a.per - 1) / a.per;
  if (a.active_slices > 1) {
    a.Cacc[0] = dlin_scratch((size_t)2 * (size_t)N, stream);
    if (a.Cacc[0] == nullptr)
      return -1;
    a.tile_cnt = dlin_counters((size_t)a.tile_off[1], stream);
    if (a.tile_cnt == nullptr)
      return -1;
  }
  if (nt == 32)
    MASKEDML_MASK_DISPATCH((dlin_direct_go<RNGSEL, 32>(a, stream)));
  else
    MASKEDML_MASK_DISPATCH((dlin_direct_go<RNGSEL, 64>(a, stream)));
  return 1;
}

static int dlin_lv3_rule_splitk(int K, int N, int NT_TILE) {
  const int ktiles = K / 128;
  if (N <= 32) {
    int sk = ktiles / 2;
    if (sk > 64)
      sk = 64;
    if (sk < 1)
      sk = 1;
    if (sk > ktiles)
      sk = ktiles;
    return sk;
  }
  return dlin_rule_splitk(K, N, NT_TILE, 128);
}

template <class RNG, int GRAIN>
static void dlin_lv3_go32(const dlin::DlinLv3FusedArgs &a, cudaStream_t stream) {
  constexpr size_t MASK_BYTES =
      ((mask_smem<RNG>::words * sizeof(unsigned int) + 127u) & ~127u);
  constexpr int SMEM = 3 * (16 + 3 * 32) * 128 + (int)MASK_BYTES;
  dim3 grid((unsigned)((a.N + 31) / 32), (unsigned)a.active_slices, 1u);
  dlin::dlin_tc_lv3_warpn_fused_kernel<RNG, 32, 3, true, GRAIN>
      <<<grid, 128, SMEM, stream>>>(a);
}

template <class RNG, int NT, bool DIRECT_A, int GRAIN>
static void dlin_lv3_go(const dlin::DlinLv3FusedArgs &a, cudaStream_t stream) {
  constexpr size_t MASK_BYTES =
      ((mask_smem<RNG>::words * sizeof(unsigned int) + 127u) & ~127u);
  constexpr int SMEM = 4 * (16 + 3 * NT) * 128 + (int)MASK_BYTES;
  dim3 grid((unsigned)((a.N + NT - 1) / NT), (unsigned)a.active_slices, 1u);
  dlin::dlin_tc_lv3_warpk_fused_kernel<RNG, NT, 4, DIRECT_A, GRAIN>
      <<<grid, 128, SMEM, stream>>>(a);
}

// Three limb levels
int dlin_tc_lv3_launch(const int64_t *A_i64, const int8_t *A_i8,
                       const int8_t *B, const int64_t *cconst, int64_t *C,
                       const int64_t *bias, const int64_t *res,
                       const int64_t *cmap, int n_valid, long long ldc, int K,
                       int N, int NL, int log2_div, int do_ts,
                       unsigned long long seed_ts, const long long *sd,
                       long long sbase, cudaStream_t stream) {
  const bool direct_a = (A_i64 != nullptr);
  if ((!direct_a && !A_i8) || !B || !cconst || !C)
    return 0;
  if (!(NL == 2 || NL == 3 || NL == 4 || NL == 8))
    return 0;
  if (direct_a && NL != 8)
    return 0;
  if (K <= 0 || N <= 0 || (K & 127) != 0)
    return 0;
  if (direct_a && (((uintptr_t)A_i64 & 15) != 0))
    return 0;
  if (!direct_a && (((uintptr_t)A_i8 & 15) != 0))
    return 0;
  if (((uintptr_t)B & 15) != 0)
    return 0;
  if (n_valid <= 0 || n_valid > N)
    return 0;
  if (direct_a ? !do_ts || !dlin::dlin_one_word_ok(log2_div) : cmap == nullptr || log2_div != 0)
    return 0;
  if (cmap == nullptr && (N <= 16 || (N & 3) != 0 || n_valid != N || ldc != (long long)N))
    return 0;

  const int nt_sel = !direct_a ? 16 : (N <= 8) ? 8 : ((N <= 16) ? 16 : 32);
  const int sk = dlin_lv3_rule_splitk(K, N, nt_sel);
  const int ktiles = K / 128;
  const int per = (ktiles + sk - 1) / sk;
  const int active_slices = (ktiles + per - 1) / per;
  const int num_tiles = (N + nt_sel - 1) / nt_sel;

  unsigned long long *Cacc = nullptr;
  unsigned int *cnt = nullptr;
  if (active_slices > 1) {
    Cacc = dlin_scratch((size_t)2 * (size_t)N, stream);
    if (Cacc == nullptr)
      return -1;
    cnt = dlin_counters((size_t)num_tiles, stream);
    if (cnt == nullptr)
      return -1;
  }
  dlin::DlinLv3FusedArgs a{
      A_i64,
      A_i8,
      B,
      cconst,
      bias,
      res,
      cmap,
      C,
      Cacc,
      cnt,
      K,
      N,
      NL,
      n_valid,
      ldc,
      per,
      active_slices,
      log2_div,
      log2_div > 0 ? 1 : 0,
      seed_ts,
      sd,
      sbase};
  if (!direct_a) {
    dlin_lv3_go<NoDrawStream, 16, false, 1>(a, stream);
  } else if (cmap == nullptr) {
    MASKEDML_MASK_DISPATCH((dlin_lv3_go32<RNGSEL, 4>(a, stream)));
  } else {
    MASKEDML_MASK_DISPATCH(({
      constexpr int GRAIN = dlin::dlin_scatter_grain<RNGSEL>::value;
      if (nt_sel == 32)
        dlin_lv3_go32<RNGSEL, GRAIN>(a, stream);
      else if (nt_sel == 16)
        dlin_lv3_go<RNGSEL, 16, true, GRAIN>(a, stream);
      else
        dlin_lv3_go<RNGSEL, 8, true, GRAIN>(a, stream);
    }));
  }
  return 1;
}

MASKEDML_AES_ROOT_DEFINE
