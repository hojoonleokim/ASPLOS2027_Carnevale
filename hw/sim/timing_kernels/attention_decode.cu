// One decode step: attention products QK^T with N cached keys and PV with K cached values, for the M queries of a key-value head: software kernels and kernels with 64-bit limb accumulation
#include <type_traits>
#include "aes_root.cuh"
#include "trunc_ts.cuh"
#include "mask_stream.cuh"
#include "limb_accumulation.cuh"

MASKEDML_AES_ROOT_DEFINE

// Random numbers that are 0 and cost nothing, for the times without masks
struct ZeroStream {};
template <> struct MaskBlock<ZeroStream> {};
__device__ __forceinline__ void mask_init(ZeroStream*, const MaskBlock<ZeroStream>&, unsigned long long, unsigned long long, unsigned long long) {}
__device__ __forceinline__ unsigned int curand(ZeroStream*) { return 0u; }

namespace limb {
template <class RNG> constexpr bool masked = std::is_same<RNG, PhiloxStream>::value;

// h batches, G key-value heads; shares of A (x: M x K) and B (y: K x N or, for QK^T, N x K) with their strides; the output z is truncated by ts_k bits, multiplied by cmul and truncated by ts_k2 bits
struct Args {
  const int64_t* x;
  const int64_t* y;
  int64_t* z;
  u64* zacc;
  long long h, G, M, K, N;
  long long sx0, sxg, sxm, sxk;
  long long sy0, syg, syk, syn;
  u64 seed_b, seed_rc, seed_t, seed_t2;
  int yrep;
  int ts_k, ts_k2;
  long long cmul;
  int KC;  // PV: steps of 32 columns per block
};

// Shared memory: limbs of A, their sums, and stages of 32 columns of both shares of B
constexpr u64 kCenter = 0x8080808080808080ull;
constexpr int B_PITCH = 272, B_SHARE = 32 * B_PITCH, B_BYTES = 2 * B_SHARE;
constexpr int STAGES = 2, PV_STAGES = 3;
constexpr int QK_PITCH = 128 + 16, QK_A_BYTES = 8 * 16 * QK_PITCH, QK_SMEM = QK_A_BYTES + 128 + STAGES * B_BYTES;
constexpr int A_PITCH = 36;
__host__ __device__ __forceinline__ int pv_a_bytes(int M) { return ((8 * (2 * M) * A_PITCH + 15) & ~15); }
__host__ __device__ __forceinline__ int pv_smem_bytes(int M) { return pv_a_bytes(M) + 128 + PV_STAGES * B_BYTES; }
__host__ __device__ __forceinline__ int qk_a_bytes(int M) { return 8 * (2 * M) * QK_PITCH; }
__host__ __device__ __forceinline__ int qk_limb_smem_bytes(int M) { return qk_a_bytes(M) + 128 + STAGES * B_BYTES; }
__host__ __device__ __forceinline__ int pv_limb_smem_bytes(int M, int n_stages) { return 2 * pv_a_bytes(M) + 128 + n_stages * 2 * B_BYTES; }

template <class RNG>
__device__ __forceinline__ void draw_pair(const MaskBlock<RNG>& mblk, u64 seed, u64 blk, u64& v0, u64& v1) {
  if constexpr (!masked<RNG>) { v0 = 0ULL; v1 = 0ULL; return; }
  RNG st;
  mask_init(&st, mblk, seed, blk, 0);
  const u64 a = curand(&st), b = curand(&st), c = curand(&st), d = curand(&st);
  v0 = (a << 32) | b;
  v1 = (c << 32) | d;
}
template <class RNG>
__device__ __forceinline__ void draw_masks(const MaskBlock<RNG>& mblk, u64 seed, long long e_base, int q, u64 (&sv)[2]) {
  draw_pair(mblk, seed, (u64)(e_base + 2 * q) >> 1, sv[0], sv[1]);
}
__device__ __forceinline__ u64 add_u64(u64 a, u64 b) { u64 r; asm("add.u64 %0, %1, %2;" : "=l"(r) : "l"(a), "l"(b)); return r; }
__device__ __forceinline__ void split_signed(u64 v, int8_t* s) {
  long long rr = (long long)v;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    int d = (int)(((rr & 255) + 128) & 255) - 128;
    s[j] = (int8_t)d;
    rr = (rr - d) >> 8;
  }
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
__device__ __forceinline__ void mma16(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
               "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a0), "r"(a1), "r"(b0));
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// Copies 32 columns of both shares of B
__device__ __forceinline__ void copy_b32(int8_t* st, const int64_t* yb0, const int64_t* yb1, long long KS, long long key0, long long dim0, int tid) {
  const int r0 = tid >> 4;
  const int c  = tid & 15;
  const long long base_off = (key0 + r0) * KS + dim0 + 2 * c;
  const long long step = 8LL * KS;
  const int64_t* p0 = yb0 + base_off;
  const int64_t* p1 = yb1 + base_off;
  int8_t* d0 = st + r0 * B_PITCH + c * 16;
  int8_t* d1 = d0 + B_SHARE;
  #pragma unroll
  for (int j = 0; j < 4; ++j) cp_async16(d0 + j * (8 * B_PITCH), p0 + j * step);
  #pragma unroll
  for (int j = 0; j < 4; ++j) cp_async16(d1 + j * (8 * B_PITCH), p1 + j * step);
}

// Splits A into limbs in shared memory and sums it: QK^T in the software kernel, PV, and QK^T with limb accumulation
__device__ __forceinline__ void split_a(int8_t* sA, u64* sSum, const int64_t* xb0, const int64_t* xb1, long long sxm, long long sxk, int M, int tid) {
  const int slot = tid >> 3, part = tid & 7;
  const int u = slot >> 3, m = slot & 7;
  const int64_t* xb = u ? xb1 : xb0;
  const bool live = (m < M);
  const int64_t* src = xb + (long long)m * sxm + (long long)(part * 16) * sxk;
  u64 sum = 0;
  #pragma unroll
  for (int kk = 0; kk < 16; ++kk) {
    const u64 v = live ? (u64)src[(long long)kk * sxk] : 0ULL;
    sum += v;
    int8_t lim[8];
    split_signed(v, lim);
    int8_t* dst = sA + (size_t)slot * QK_PITCH + part * 16 + kk;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
      dst[(size_t)i * 16 * QK_PITCH] = lim[i];
  }
  sum += __shfl_xor_sync(0xffffffffu, sum, 1);
  sum += __shfl_xor_sync(0xffffffffu, sum, 2);
  sum += __shfl_xor_sync(0xffffffffu, sum, 4);
  if (part == 0) sSum[slot] = sum;
}
__device__ __forceinline__ void split_a32(int8_t* sA, u64* sSum, const int64_t* xb0, const int64_t* xb1, long long sxm, long long sxk, long long c0, int M, int tid, bool reset_sum) {
  const int slot = tid >> 3, part = tid & 7;
  const int u = slot >> 3, m = slot & 7;
  const bool live = (m < M);
  const int64_t* xb = u ? xb1 : xb0;
  const int64_t* src = xb + (long long)m * sxm + (c0 + (long long)(part * 4)) * sxk;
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
      int8_t* dst = sA + (size_t)dst_slot * A_PITCH + part * 4 + kk;
      #pragma unroll
      for (int i = 0; i < 8; ++i)
        dst[(size_t)i * row_str * A_PITCH] = lim[i];
    }
  }
  sum += __shfl_xor_sync(0xffffffffu, sum, 1);
  sum += __shfl_xor_sync(0xffffffffu, sum, 2);
  sum += __shfl_xor_sync(0xffffffffu, sum, 4);
  if (part == 0) {
    if (reset_sum) sSum[slot] = sum;
    else sSum[slot] += sum;
  }
}
__device__ __forceinline__ void split_a_compact(int8_t* sA, u64* sSum, const int64_t* xb0, const int64_t* xb1, long long sxm, long long sxk, int M, int tid) {
  const int slot = tid >> 3, part = tid & 7;
  const int u = slot >> 3, m = slot & 7;
  const bool live = (m < M);
  const int64_t* xb = u ? xb1 : xb0;
  const int64_t* src = xb + (long long)m * sxm + (long long)(part * 16) * sxk;
  const int row_str = 2 * M;
  const int dst_slot = u * M + m;
  u64 sum = 0ULL;
  if (live) {
    #pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
      const u64 v = (u64)src[(long long)kk * sxk];
      sum += v;
      int8_t lim[8];
      split_signed(v, lim);
      int8_t* dst = sA + (size_t)dst_slot * QK_PITCH + part * 16 + kk;
      #pragma unroll
      for (int i = 0; i < 8; ++i)
        dst[(size_t)i * row_str * QK_PITCH] = lim[i];
    }
  }
  sum += __shfl_xor_sync(0xffffffffu, sum, 1);
  sum += __shfl_xor_sync(0xffffffffu, sum, 2);
  sum += __shfl_xor_sync(0xffffffffu, sum, 4);
  if (part == 0) sSum[slot] = sum;
}

// Software: 32 columns of B are refreshed, split and multiplied; one accumulator per limb sum
__device__ __forceinline__ void mma_pairs_qk(int (&acc)[8][2][4], const int8_t* sA, int koff, const uint32_t (&B)[2][8], int lane) {
  const int g = lane >> 2, q = lane & 3;
  const int off = koff + q * 4;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int8_t* base = sA + (size_t)i * 16 * QK_PITCH;
    const uint32_t a0 = *(const uint32_t*)(base + (size_t)g * QK_PITCH + off);
    const uint32_t a1 = *(const uint32_t*)(base + (size_t)(g + 8) * QK_PITCH + off);
    #pragma unroll
    for (int j = 0; j + i < 8; ++j) {
      mma16(acc[i + j][0], a0, a1, B[0][j]);
      mma16(acc[i + j][1], a0, a1, B[1][j]);
    }
  }
}
template <class RNG>
__device__ __forceinline__ void qk_software_step(const MaskBlock<RNG>& mblk, int (&acc)[8][2][4], const int8_t* st, const int8_t* sA, int kc, u64 seed_b, long long i, long long K, long long N, long long kglob0, long long nglob, int warp, int lane) {
  const int g4 = lane >> 2, q = lane & 3;
  for (int half = 0; half < 2; ++half) {
    const int kk0 = half * 16 + q * 4;
    u64 yp0[4], yp1[4];
    if constexpr (masked<RNG>) {
      #pragma unroll
      for (int p2 = 0; p2 < 2; ++p2) {
        const int kka = kk0 + p2 * 2;
        const u64 e0 = (u64)((i * N + nglob) * K + (kglob0 + kka));
        u64 r0, r1;
        draw_pair(mblk, seed_b, e0 >> 1, r0, r1);
        const int8_t* pa = st + (warp * 8 + g4) * B_PITCH + kka * 8;
        const ulonglong2 v0 = *(const ulonglong2*)(pa);
        const ulonglong2 v1 = *(const ulonglong2*)(pa + B_SHARE);
        yp0[p2 * 2 + 0] = v0.x + r0;
        yp1[p2 * 2 + 0] = v1.x - r0;
        yp0[p2 * 2 + 1] = v0.y + r1;
        yp1[p2 * 2 + 1] = v1.y - r1;
      }
    } else {
      #pragma unroll
      for (int d = 0; d < 4; ++d) {
        const int kk = kk0 + d;
        const int8_t* p = st + (warp * 8 + g4) * B_PITCH + kk * 8;
        yp0[d] = *(const u64*)(p);
        yp1[d] = *(const u64*)(p + B_SHARE);
      }
    }
    uint32_t B[2][8];
    planes4(yp0, B[0]);
    planes4(yp1, B[1]);
    mma_pairs_qk(acc, sA, kc * 32 + half * 16, B, lane);
  }
}
__device__ __forceinline__ void mma_pairs_pv(int (&acc)[8][4], const int8_t* sA, int koff, int M_int, const uint32_t (&Bv)[8], int lane) {
  const int g = lane >> 2, q = lane & 3;
  const int off = koff + q * 4;
  const int row_str = 2 * M_int;
  const bool m_live = (g < M_int);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int8_t* base = sA + (size_t)i * row_str * A_PITCH;
    const uint32_t a0 = m_live ? *(const uint32_t*)(base + (size_t)g * A_PITCH + off) : 0u;
    const uint32_t a1 = m_live ? *(const uint32_t*)(base + (size_t)(M_int + g) * A_PITCH + off) : 0u;
    #pragma unroll
    for (int j = 0; j + i < 8; ++j) {
      mma16(acc[i + j], a0, a1, Bv[j]);
    }
  }
}
template <class RNG>
__device__ __forceinline__ void pv_software_step(const MaskBlock<RNG>& mblk, u64 (&zc0)[2], u64 (&zc1)[2], const int8_t* st, const int8_t* sA, int M_int, u64 seed_b, long long i, long long K, long long N, long long kglob0, long long nglob, int warp, int lane) {
  const int g4 = lane >> 2, q = lane & 3;
  #pragma unroll 1
  for (int half = 0; half < 2; ++half) {
    const int kk0 = half * 16 + q * 4;
    u64 yp0[4], yp1[4];
    if constexpr (masked<RNG>) {
      #pragma unroll
      for (int p2 = 0; p2 < 2; ++p2) {
        const int kka = kk0 + p2 * 2;
        const u64 e0 = (u64)((i * N + nglob) * K + (kglob0 + kka));
        u64 r0, r1;
        draw_pair(mblk, seed_b, e0 >> 1, r0, r1);
        const int8_t* pa = st + kka * B_PITCH + (warp * 8 + g4) * 8;
        yp0[p2 * 2 + 0] = *(const u64*)(pa) + r0;
        yp1[p2 * 2 + 0] = *(const u64*)(pa + B_SHARE) - r0;
        yp0[p2 * 2 + 1] = *(const u64*)(pa + B_PITCH) + r1;
        yp1[p2 * 2 + 1] = *(const u64*)(pa + B_PITCH + B_SHARE) - r1;
      }
    } else {
      #pragma unroll
      for (int d = 0; d < 4; ++d) {
        const int kk = kk0 + d;
        const int8_t* p = st + kk * B_PITCH + (warp * 8 + g4) * 8;
        yp0[d] = *(const u64*)(p);
        yp1[d] = *(const u64*)(p + B_SHARE);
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
      for (int j = 0; j < 8; ++j) Bv[j] = (v == 0) ? B0[j] : B1[j];
      int acc[8][4];
      #pragma unroll
      for (int t = 0; t < 8; ++t)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[t][r] = 0;
      mma_pairs_pv(acc, sA, koff, M_int, Bv, lane);
      if (v == 0) {
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
          zc0[c] += horner1(acc, c);
          zc1[c] = add_u64(zc1[c], horner1(acc, 2 + c));
        }
      } else {
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
          zc1[c] = add_u64(zc1[c], horner1(acc, c));
          zc1[c] = add_u64(zc1[c], horner1(acc, 2 + c));
        }
      }
    }
  }
}

template <class RNG>
__global__ void __launch_bounds__(128, 4) qk_software_kernel(Args A) {
  MaskBlock<RNG> mblk;
  extern __shared__ __align__(16) int8_t storage[];
  int8_t* sA = storage;
  u64* sSum = (u64*)(storage + QK_A_BYTES);
  int8_t* stages = storage + QK_A_BYTES + 128;
  const u64 seed_b = A.seed_b;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g4 = lane >> 2, q = lane & 3;
  const long long g = blockIdx.y, bh = blockIdx.z;
  const long long i = bh * A.G + g;
  const long long M = A.M, K = A.K, N = A.N;
  const int64_t* xb0 = A.x + bh * A.sx0 + g * A.sxg;
  const int64_t* xb1 = xb0 + A.h * A.sx0;
  const int64_t* yb0 = A.y + bh * A.sy0 + (g / A.yrep) * A.syg;
  const int64_t* yb1 = yb0 + A.h * A.sy0;
  const long long key0 = (long long)blockIdx.x * 32;
  copy_b32(stages + 0 * B_BYTES, yb0, yb1, A.syn, key0, 0, tid);
  cp_commit();
  split_a(sA, sSum, xb0, xb1, A.sxm, A.sxk, (int)M, tid);
  const long long nB = key0 + warp * 8 + g4;
  int acc[8][2][4];
  #pragma unroll
  for (int t = 0; t < 8; ++t)
    #pragma unroll
    for (int v = 0; v < 2; ++v)
      #pragma unroll
      for (int r = 0; r < 4; ++r) acc[t][v][r] = 0;
  #pragma unroll 1
  for (int kc = 0; kc < 4; ++kc) {
    if (kc + 1 < 4) {
      copy_b32(stages + ((kc + 1) & 1) * B_BYTES, yb0, yb1, A.syn, key0, (kc + 1) * 32, tid);
      cp_commit();
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();
    const int8_t* st = stages + (kc & 1) * B_BYTES;
    qk_software_step(mblk, acc, st, sA, kc, seed_b, i, K, N, (long long)kc * 32, nB, warp, lane);
    if (kc < 2) __syncthreads();
  }
  const int m = g4;
  if (m >= M) return;
  const u64 cc0 = kCenter * sSum[m];
  const u64 cc1 = kCenter * sSum[8 + m];
  int64_t* z0p = A.z + i * M * N;
  int64_t* z1p = A.z + (A.h * A.G + i) * M * N;
  u64 sv_ep[2];
  const long long e_base = i * M * N + (long long)m * N + key0 + warp * 8;
  draw_masks(mblk, A.seed_rc, e_base, q, sv_ep);
  const u64 s1 = A.seed_t;
  const u64 s2 = A.seed_t2;
  #pragma unroll
  for (int c = 0; c < 2; ++c) {
    const long long n = key0 + warp * 8 + 2 * q + c;
    const long long e = i * M * N + m * N + n;
    const u64 s = sv_ep[c];
    const u64 P00 = horner(acc, 0, c) + cc0;
    const u64 h01 = horner(acc, 1, c);
    const u64 h10 = horner(acc, 0, 2 + c);
    const u64 h11 = horner(acc, 1, 2 + c);
    u64 v0 = P00 + s;
    u64 t = add_u64(0ULL - s, h01);
    t = add_u64(t, cc0);
    t = add_u64(t, h10);
    t = add_u64(t, cc1);
    t = add_u64(t, h11);
    u64 v1 = add_u64(t, cc1);
    if (A.ts_k) {
      long long q0, q1;
      ts::ts_biased_pair<RNG>(mblk, s1, (u64)e, v0, v1, A.ts_k, &q0, &q1);
      v0 = (u64)q0; v1 = (u64)q1;
    }
    if (A.cmul) {
      v0 *= (u64)A.cmul; v1 *= (u64)A.cmul;
      if (A.ts_k2) {
        long long q0, q1;
        ts::ts_biased_pair<RNG>(mblk, s2, (u64)e, v0, v1, A.ts_k2, &q0, &q1);
        v0 = (u64)q0; v1 = (u64)q1;
      }
    }
    z0p[m * N + n] = (int64_t)v0;
    z1p[m * N + n] = (int64_t)v1;
  }
}

template <class RNG>
__global__ void __launch_bounds__(128, 4) pv_software_kernel(Args A) {
  MaskBlock<RNG> mblk;
  extern __shared__ __align__(16) int8_t storage[];
  const int M_int = (int)A.M;
  const int a_bytes = pv_a_bytes(M_int);
  int8_t* sA = storage;
  u64* sSum = (u64*)(storage + a_bytes);
  int8_t* stages = storage + a_bytes + 128;
  const int KC = A.KC;
  const int Kc = KC * 32;
  const u64 seed_b = A.seed_b;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g4 = lane >> 2, q = lane & 3;
  const long long g = blockIdx.y, bh = blockIdx.z;
  const long long slice = blockIdx.x >> 2;
  const long long dim0 = (blockIdx.x & 3) * 32;
  const long long i = bh * A.G + g;
  const long long M = A.M, K = A.K, N = A.N;
  const long long Bb = A.h * A.G;
  const int64_t* xb0 = A.x + bh * A.sx0 + g * A.sxg;
  const int64_t* xb1 = xb0 + A.h * A.sx0;
  const int64_t* yb0 = A.y + bh * A.sy0 + (g / A.yrep) * A.syg;
  const int64_t* yb1 = yb0 + A.h * A.sy0;
  const long long k0 = slice * Kc;
  const long long total_chunks = K / 32;
  const long long chunk0 = slice * (long long)KC;
  if (chunk0 >= total_chunks) return;
  const int kc_end = (int)min((long long)KC, total_chunks - chunk0);
  copy_b32(stages + 0 * B_BYTES, yb0, yb1, A.syk, k0, dim0, tid);
  cp_commit();
  if (kc_end > 1) copy_b32(stages + 1 * B_BYTES, yb0, yb1, A.syk, k0 + 32, dim0, tid);
  cp_commit();
  const long long nB = dim0 + warp * 8 + g4;
  u64 zc0[2] = {0ULL, 0ULL}, zc1[2] = {0ULL, 0ULL}, rsv[2] = {0ULL, 0ULL};
  if (g4 < M) {
    const long long e_base = (slice + 1) * Bb * M * N + i * M * N + (long long)g4 * N + dim0 + warp * 8;
    draw_masks(mblk, A.seed_rc, e_base, q, rsv);
    #pragma unroll
    for (int c = 0; c < 2; ++c) zc1[c] = rsv[c];
  }
  int cur_st = 0, nxt_st = 2;
  #pragma unroll 1
  for (int kc = 0; kc < kc_end; ++kc) {
    if (kc + 2 < kc_end)
      copy_b32(stages + nxt_st * B_BYTES, yb0, yb1, A.syk, k0 + (long long)(kc + 2) * 32, dim0, tid);
    cp_commit();
    split_a32(sA, sSum, xb0, xb1, A.sxm, A.sxk, k0 + (long long)kc * 32, M_int, tid, kc == 0);
    cp_wait<PV_STAGES - 1>();
    __syncthreads();
    const int8_t* st = stages + cur_st * B_BYTES;
    if (++cur_st == PV_STAGES) cur_st = 0;
    if (++nxt_st == PV_STAGES) nxt_st = 0;
    pv_software_step(mblk, zc0, zc1, st, sA, M_int, seed_b, i, K, N, k0 + (long long)kc * 32, nB, warp, lane);
    if (kc + 1 < kc_end) __syncthreads();
  }
  const int m = g4;
  if (m >= M) return;
  const u64 cc0 = kCenter * sSum[m];
  const u64 cc1 = kCenter * sSum[8 + m];
  u64* zacc0 = A.zacc + i * M * N;
  u64* zacc1 = A.zacc + Bb * M * N + i * M * N;
  #pragma unroll
  for (int c = 0; c < 2; ++c) {
    const long long n = dim0 + warp * 8 + 2 * q + c;
    const u64 rs = rsv[c];
    const u64 P00 = zc0[c] + cc0;
    u64 u = add_u64(zc1[c], cc0);
    u = add_u64(u, cc1);
    const u64 t = add_u64(u, cc1);
    atomicAdd(zacc0 + m * N + n, P00);
    atomicAdd(zacc1 + m * N + n, t);
    atomicAdd(zacc1 + m * N + n, 0ULL - rs);
  }
}

// PV: sums over the blocks of one output, started with the masks and truncated at the end
template <class RNG>
__global__ void init_sums_kernel(u64* __restrict__ zacc, long long n, u64 seed_s) {
  MaskBlock<RNG> mblk;
  const long long tid = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  const long long e0 = tid * 2;
  if (e0 >= n) return;
  u64 s0, s1;
  draw_pair(mblk, seed_s, (u64)tid, s0, s1);
  zacc[e0] = s0;
  zacc[n + e0] = 0ULL - s0;
  if (e0 + 1 < n) {
    zacc[e0 + 1] = s1;
    zacc[n + e0 + 1] = 0ULL - s1;
  }
}
template <class RNG>
__global__ void finish_sums_kernel(const u64* __restrict__ zacc, int64_t* __restrict__ z, long long n, int ts_k, int ts_k2, long long cmul, u64 seed_t, u64 seed_t2) {
  MaskBlock<RNG> mblk;
  const long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (e >= n) return;
  u64 v0 = zacc[e], v1 = zacc[n + e];
  if (ts_k) {
    long long q0, q1;
    ts::ts_biased_pair<RNG>(mblk, seed_t, (u64)e, v0, v1, ts_k, &q0, &q1);
    v0 = (u64)q0; v1 = (u64)q1;
  }
  if (cmul) {
    v0 *= (u64)cmul; v1 *= (u64)cmul;
    if (ts_k2) {
      long long q0, q1;
      ts::ts_biased_pair<RNG>(mblk, seed_t2, (u64)e, v0, v1, ts_k2, &q0, &q1);
      v0 = (u64)q0; v1 = (u64)q1;
    }
  }
  z[e] = (int64_t)v0;
  z[n + e] = (int64_t)v1;
}

// The represented instruction as mma.sync: 16 x 8 outputs, 64 columns of K in two halves. order and zero (always 0) keep the two MMAs together
__device__ __forceinline__ void keep(int& x) { asm volatile("" : "+r"(x)); }
__device__ __forceinline__ void init_high_words(int (&h)[2][4]) {
  #pragma unroll
  for (int r = 0; r < 8; r += 2) {
#if EXACT
    h[r >> 2][r & 3] = h[r >> 2][(r & 3) + 1] = 0;
#else
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(h[r >> 2][r & 3]), "=r"(h[r >> 2][(r & 3) + 1]) : "r"((threadIdx.x & 31u) * 8u + r * 4u));
#endif
  }
}
__device__ __forceinline__ void mma32(int (&c)[4], const u32 (&a)[4], const u32 (&b)[2]) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void mma64_sync(int (&acc_lo)[4], int (&acc_hi)[4], int w, const u32 (&a_k0)[4], const u32 (&a_k1)[4], const u32 (&b_k0)[2], const u32 (&b_k1)[2], int& order, int zero) {
  acc_lo[0] ^= order & zero;
#if EXACT
  int f[4] = {0, 0, 0, 0};
  mma32(f, a_k0, b_k0);
  mma32(f, a_k1, b_k1);
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const u64 acc = ((static_cast<u64>(static_cast<u32>(acc_hi[r])) << 32) | static_cast<u32>(acc_lo[r])) + (static_cast<u64>(static_cast<int64_t>(f[r])) << (8 * w));
    acc_lo[r] = static_cast<int>(static_cast<u32>(acc)); acc_hi[r] = static_cast<int>(static_cast<u32>(acc >> 32));
  }
#else
  mma32(acc_lo, a_k0, b_k0);
  order = acc_lo[0];
  mma32(acc_lo, a_k1, b_k1);
#endif
}

// 32 columns of B, refreshed and split; limb j of share v is in B[v][j]
template <class RNG, bool KEYS>
__device__ __forceinline__ void split_b32(const MaskBlock<RNG>& mblk, uint32_t (&B)[2][8][2], const int8_t* st, u64 seed_b, long long i, long long K, long long N, long long kglob0, long long nglob, int warp, int lane) {
  const int g4 = lane >> 2, q = lane & 3;
  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int kk0 = half * 16 + q * 4;
    u64 yp0[4], yp1[4];
    #pragma unroll
    for (int p2 = 0; p2 < 2; ++p2) {
      u64 r0 = 0ULL, r1 = 0ULL;
      const int kka = kk0 + p2 * 2;
      if constexpr (masked<RNG>) {
        const u64 e0 = (u64)((i * N + nglob) * K + (kglob0 + kka));
        draw_pair(mblk, seed_b, e0 >> 1, r0, r1);
      }
      if constexpr (KEYS) {
        const int8_t* pa = st + (warp * 8 + g4) * B_PITCH + kka * 8;
        const ulonglong2 v0 = *(const ulonglong2*)(pa);
        const ulonglong2 v1 = *(const ulonglong2*)(pa + B_SHARE);
        yp0[p2 * 2 + 0] = v0.x + r0;
        yp1[p2 * 2 + 0] = v1.x - r0;
        yp0[p2 * 2 + 1] = v0.y + r1;
        yp1[p2 * 2 + 1] = v1.y - r1;
      } else {
        const int8_t* pa = st + kka * B_PITCH + (warp * 8 + g4) * 8;
        yp0[p2 * 2 + 0] = *(const u64*)(pa) + r0;
        yp1[p2 * 2 + 0] = *(const u64*)(pa + B_SHARE) - r0;
        yp0[p2 * 2 + 1] = *(const u64*)(pa + B_PITCH) + r1;
        yp1[p2 * 2 + 1] = *(const u64*)(pa + B_PITCH + B_SHARE) - r1;
      }
    }
    uint32_t b0[8], b1[8];
    planes4(yp0, b0);
    planes4(yp1, b1);
    #pragma unroll
    for (int j = 0; j < 8; ++j) { B[0][j][half] = b0[j]; B[1][j][half] = b1[j]; }
  }
}
// Limb of 32 columns of A: rows 0 to 7 are share 0, rows 8 to 15 share 1
__device__ __forceinline__ void load_a32(uint32_t (&a)[4], const int8_t* limb, int pitch, int koff, int M_int, bool live, int lane) {
  const int g4 = lane >> 2, q = lane & 3;
  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int off = koff + half * 16 + q * 4;
    a[2 * half + 0] = live ? *(const uint32_t*)(limb + (size_t)g4 * pitch + off) : 0u;
    a[2 * half + 1] = live ? *(const uint32_t*)(limb + (size_t)(M_int + g4) * pitch + off) : 0u;
  }
}

template <class RNG, bool TRUNCATE>
__global__ void LIMB_LAUNCH_BOUNDS(128, 4) qk_limb_kernel(Args A) {
  MaskBlock<RNG> mblk;
  extern __shared__ __align__(16) int8_t storage[];
  const int M_int = (int)A.M;
  const int a_bytes = qk_a_bytes(M_int);
  int8_t* sA = storage;
  u64* sSum = reinterpret_cast<u64*>(storage + a_bytes);
  int8_t* stages = storage + a_bytes + 128;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g4 = lane >> 2, q = lane & 3;
  const long long g = blockIdx.y, bh = blockIdx.z;
  const long long i = bh * A.G + g;
  const long long M = A.M, K = A.K, N = A.N;
  const int64_t* xb0 = A.x + bh * A.sx0 + g * A.sxg;
  const int64_t* xb1 = xb0 + A.h * A.sx0;
  const int64_t* yb0 = A.y + bh * A.sy0 + (g / A.yrep) * A.syg;
  const int64_t* yb1 = yb0 + A.h * A.sy0;
  const long long key0 = (long long)blockIdx.x * 32;
  copy_b32(stages + 0 * B_BYTES, yb0, yb1, A.syn, key0, 0, tid);
  copy_b32(stages + 1 * B_BYTES, yb0, yb1, A.syn, key0, 32, tid);
  cp_commit();
  split_a_compact(sA, sSum, xb0, xb1, A.sxm, A.sxk, M_int, tid);
  const long long nB = key0 + warp * 8 + g4;
  int acc_lo[2][4], acc_hi[2][4];
  #pragma unroll
  for (int v = 0; v < 2; ++v)
    #pragma unroll
    for (int r = 0; r < 4; ++r) acc_lo[v][r] = 0;
  init_high_words(acc_hi);
  int order = 0; const int zero = M_int >> 30;
  #pragma unroll 1
  for (int ks = 0; ks < 2; ++ks) {
    cp_wait<0>();
    __syncthreads();
    uint32_t B0[2][8][2], B1[2][8][2];
    split_b32<RNG, true>(mblk, B0, stages + 0 * B_BYTES, A.seed_b, i, K, N, (long long)ks * 64, nB, warp, lane);
    split_b32<RNG, true>(mblk, B1, stages + 1 * B_BYTES, A.seed_b, i, K, N, (long long)ks * 64 + 32, nB, warp, lane);
    // never true: this use of the limbs keeps the compiler from finishing some of them between the two MMAs of an instruction
    if (zero) {
      #pragma unroll
      for (int r = 0; r < 32; ++r) reinterpret_cast<volatile uint32_t*>(sA)[tid + r * 128] = B1[r >> 4][(r >> 1) & 7][r & 1];
    }
    // B is in registers: the shared memory takes the other 64 columns while the MMAs run
    if (ks == 0) {
      long long syn = A.syn;
      asm volatile("" : "+l"(syn));  // the row addresses are computed again instead of being held in 16 registers
      __syncthreads();
      copy_b32(stages + 0 * B_BYTES, yb0, yb1, syn, key0, 64, tid);
      copy_b32(stages + 1 * B_BYTES, yb0, yb1, syn, key0, 96, tid);
      cp_commit();
    }
    int la = 0;  // place of limb ii of A: one register that moves on
    // limbs of A one after the other, the last three together: with this grouping the two MMAs of every instruction are neighbours in the machine code
    #pragma unroll
    for (int i0 = 0; i0 < 6; ++i0) {
      const int i1 = (i0 == 5) ? 8 : i0 + 1;
      uint32_t a0[3][4], a1[3][4];
      #pragma unroll
      for (int ii = i0; ii < i1; ++ii) {
        uint32_t (&h0)[4] = a0[ii - i0]; const uint32_t (&h1)[4] = a1[ii - i0];
        load_a32(a0[ii - i0], sA + la, QK_PITCH, ks * 64, M_int, g4 < M_int, lane);
        load_a32(a1[ii - i0], sA + la, QK_PITCH, ks * 64 + 32, M_int, g4 < M_int, lane);
        h0[0] ^= (h1[0] ^ h1[1] ^ h1[2] ^ h1[3]) & (uint32_t)zero;  // the instructions of this limb start when both halves are loaded
        la += 2 * M_int * QK_PITCH;
        asm volatile("" : "+r"(la));
      }
      #pragma unroll
      for (int ii = i0; ii < i1; ++ii)
        #pragma unroll
        for (int jj = 0; jj + ii < 8; ++jj)
          #pragma unroll
          for (int v = 0; v < 2; ++v) mma64_sync(acc_lo[v], acc_hi[v], ii + jj, a0[ii - i0], a1[ii - i0], B0[v][jj], B1[v][jj], order, zero);
    }
    #pragma unroll
    for (int v = 0; v < 2; ++v)
      #pragma unroll
      for (int r = 0; r < 4; ++r) keep(acc_hi[v][r]);
  }
  const int m = g4;
  if (m >= M) return;
  const u64 cc0 = kCenter * sSum[m];
  const u64 cc1 = kCenter * sSum[8 + m];
  int64_t* z0p = A.z + i * M * N;
  int64_t* z1p = A.z + (A.h * A.G + i) * M * N;
  u64 sv_ep[2];
  const long long e_base = i * M * N + (long long)m * N + key0 + warp * 8;
  draw_masks(mblk, A.seed_rc, e_base, q, sv_ep);
  #pragma unroll
  for (int c = 0; c < 2; ++c) {
    const long long n = key0 + warp * 8 + 2 * q + c;
    const long long e = i * M * N + m * N + n;
    const u64 s = sv_ep[c];
    const u64 p00 = ((u64)(uint32_t)acc_hi[0][c] << 32) | (uint32_t)acc_lo[0][c];
    const u64 h01 = ((u64)(uint32_t)acc_hi[1][c] << 32) | (uint32_t)acc_lo[1][c];
    const u64 h10 = ((u64)(uint32_t)acc_hi[0][2 + c] << 32) | (uint32_t)acc_lo[0][2 + c];
    const u64 h11 = ((u64)(uint32_t)acc_hi[1][2 + c] << 32) | (uint32_t)acc_lo[1][2 + c];
    u64 v0 = (p00 + cc0) + s;
    u64 t = add_u64(0ULL - s, h01);
    t = add_u64(t, cc0);
    t = add_u64(t, h10);
    t = add_u64(t, cc1);
    t = add_u64(t, h11);
    u64 v1 = add_u64(t, cc1);
    if constexpr (TRUNCATE) {
      if (A.ts_k) {
        long long q0, q1;
        ts::ts_biased_pair<RNG>(mblk, A.seed_t, (u64)e, v0, v1, A.ts_k, &q0, &q1);
        v0 = (u64)q0; v1 = (u64)q1;
      }
      if (A.cmul) {
        v0 *= (u64)A.cmul; v1 *= (u64)A.cmul;
        if (A.ts_k2) {
          long long q0, q1;
          ts::ts_biased_pair<RNG>(mblk, A.seed_t2, (u64)e, v0, v1, A.ts_k2, &q0, &q1);
          v0 = (u64)q0; v1 = (u64)q1;
        }
      }
    }
    z0p[m * N + n] = (int64_t)v0;
    z1p[m * N + n] = (int64_t)v1;
  }
}

// N_STAGES stages of 64 columns of B in shared memory
template <class RNG, int N_STAGES>
__global__ void LIMB_LAUNCH_BOUNDS(128, N_STAGES == 1 ? 4 : 3) pv_limb_kernel(Args A) {
  MaskBlock<RNG> mblk;
  extern __shared__ __align__(16) int8_t storage[];
  const int M_int = (int)A.M;
  const int a_bytes = pv_a_bytes(M_int);
  int8_t* sA0 = storage;
  int8_t* sA1 = storage + a_bytes;
  u64* sSum = reinterpret_cast<u64*>(storage + 2 * a_bytes);
  int8_t* stages = storage + 2 * a_bytes + 128;
  const int KC = A.KC;
  const int Kc = KC * 32;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g4 = lane >> 2, q = lane & 3;
  const long long g = blockIdx.y, bh = blockIdx.z;
  const long long slice = blockIdx.x >> 2;
  const long long dim0 = (blockIdx.x & 3) * 32;
  const long long i = bh * A.G + g;
  const long long M = A.M, K = A.K, N = A.N;
  const long long Bb = A.h * A.G;
  const int64_t* xb0 = A.x + bh * A.sx0 + g * A.sxg;
  const int64_t* xb1 = xb0 + A.h * A.sx0;
  const int64_t* yb0 = A.y + bh * A.sy0 + (g / A.yrep) * A.syg;
  const int64_t* yb1 = yb0 + A.h * A.sy0;
  const long long k0 = slice * Kc;
  const long long total_chunks = K / 32;
  const long long chunk0 = slice * (long long)KC;
  if (chunk0 >= total_chunks) return;
  const int kc_end = (int)min((long long)KC, total_chunks - chunk0);
  const int n_steps = (kc_end + 1) >> 1;
  auto fill = [&](int stg, int step) {
    int8_t* st = stages + (size_t)stg * 2 * B_BYTES;
    copy_b32(st, yb0, yb1, A.syk, k0 + (long long)step * 64, dim0, tid);
    if (2 * step + 1 < kc_end) copy_b32(st + B_BYTES, yb0, yb1, A.syk, k0 + (long long)step * 64 + 32, dim0, tid);
  };
  fill(0, 0);
  cp_commit();
  if constexpr (N_STAGES == 2) {
    if (n_steps > 1) fill(1, 1);
    cp_commit();
  }
  const long long nB = dim0 + warp * 8 + g4;
  int acc_lo[2][4], acc_hi[2][4];
  #pragma unroll
  for (int v = 0; v < 2; ++v)
    #pragma unroll
    for (int r = 0; r < 4; ++r) acc_lo[v][r] = 0;
  init_high_words(acc_hi);
  int order = 0; const int zero = M_int >> 30;
  int cur = 0;
  #pragma unroll 1
  for (int step = 0; step < n_steps; ++step) {
    const bool full = 2 * step + 1 < kc_end;  // false: columns 32 to 63 of this step lie beyond K, both operands are 0 there
    const long long ks0 = k0 + (long long)step * 64;
    split_a32(sA0, sSum, xb0, xb1, A.sxm, A.sxk, ks0, M_int, tid, step == 0);
    if (full) split_a32(sA1, sSum, xb0, xb1, A.sxm, A.sxk, ks0 + 32, M_int, tid, false);
    cp_wait<N_STAGES - 1>();
    __syncthreads();
    const int8_t* st = stages + (size_t)cur * 2 * B_BYTES;
    uint32_t B0[2][8][2], B1[2][8][2];
    split_b32<RNG, false>(mblk, B0, st, A.seed_b, i, K, N, ks0, nB, warp, lane);
    if (full) {
      split_b32<RNG, false>(mblk, B1, st + B_BYTES, A.seed_b, i, K, N, ks0 + 32, nB, warp, lane);
    } else {
      #pragma unroll
      for (int v = 0; v < 2; ++v)
        #pragma unroll
        for (int j = 0; j < 8; ++j) B1[v][j][0] = B1[v][j][1] = 0u;
    }
    // B is in registers: its shared memory takes the next columns while the MMAs run
    if (step + N_STAGES < n_steps) {
      __syncthreads();
      fill(cur, step + N_STAGES);
    }
    cp_commit();
    if (++cur == N_STAGES) cur = 0;
    int la = 0;  // place of limb ii of A: one register that moves on
    // limbs of A one after the other, the last three together: with this grouping the two MMAs of every instruction are neighbours in the machine code
    #pragma unroll
    for (int i0 = 0; i0 < 6; ++i0) {
      const int i1 = (i0 == 5) ? 8 : i0 + 1;
      uint32_t a0[3][4], a1[3][4];
      #pragma unroll
      for (int ii = i0; ii < i1; ++ii) {
        uint32_t (&h0)[4] = a0[ii - i0]; const uint32_t (&h1)[4] = a1[ii - i0];
        load_a32(a0[ii - i0], sA0 + la, A_PITCH, 0, M_int, g4 < M_int, lane);
        load_a32(a1[ii - i0], sA1 + la, A_PITCH, 0, M_int, (g4 < M_int) && full, lane);
        h0[0] ^= (h1[0] ^ h1[1] ^ h1[2] ^ h1[3]) & (uint32_t)zero;  // the instructions of this limb start when both halves are loaded
        la += 2 * M_int * A_PITCH;
        asm volatile("" : "+r"(la));
      }
      #pragma unroll
      for (int ii = i0; ii < i1; ++ii)
        #pragma unroll
        for (int jj = 0; jj + ii < 8; ++jj)
          #pragma unroll
          for (int v = 0; v < 2; ++v) mma64_sync(acc_lo[v], acc_hi[v], ii + jj, a0[ii - i0], a1[ii - i0], B0[v][jj], B1[v][jj], order, zero);
    }
    #pragma unroll
    for (int v = 0; v < 2; ++v)
      #pragma unroll
      for (int r = 0; r < 4; ++r) keep(acc_hi[v][r]);
    if (step + 1 < n_steps) __syncthreads();
  }
  const int m = g4;
  if (m >= M) return;
  const u64 cc0 = kCenter * sSum[m];
  const u64 cc1 = kCenter * sSum[8 + m];
  u64* zacc0 = A.zacc + i * M * N;
  u64* zacc1 = A.zacc + Bb * M * N + i * M * N;
  u64 rsv_ep[2];
  const long long e_base = (slice + 1) * Bb * M * N + i * M * N + (long long)m * N + dim0 + warp * 8;
  draw_masks(mblk, A.seed_rc, e_base, q, rsv_ep);
  #pragma unroll
  for (int c = 0; c < 2; ++c) {
    const long long n = dim0 + warp * 8 + 2 * q + c;
    const u64 rs = rsv_ep[c];
    const u64 p00 = ((u64)(uint32_t)acc_hi[0][c] << 32) | (uint32_t)acc_lo[0][c];
    const u64 h01 = ((u64)(uint32_t)acc_hi[1][c] << 32) | (uint32_t)acc_lo[1][c];
    const u64 h10 = ((u64)(uint32_t)acc_hi[0][2 + c] << 32) | (uint32_t)acc_lo[0][2 + c];
    const u64 h11 = ((u64)(uint32_t)acc_hi[1][2 + c] << 32) | (uint32_t)acc_lo[1][2 + c];
    const u64 P00 = p00 + cc0;
    u64 u = add_u64(rs, h01);
    u = add_u64(u, cc0);
    u = add_u64(u, h10);
    u = add_u64(u, cc1);
    u = add_u64(u, h11);
    const u64 t = add_u64(u, cc1);
    atomicAdd(zacc0 + m * N + n, P00);
    atomicAdd(zacc1 + m * N + n, t);
    atomicAdd(zacc1 + m * N + n, 0ULL - rs);
  }
}

// Host
template <class RNG>
void finish(const Args& a, const std::function<void()>& product) {
  const long long nz = a.h * a.G * a.M * a.N;
  init_sums_kernel<RNG><<<((nz + 1) / 2 + 255) / 256, 256>>>(a.zacc, nz, masked<RNG> ? a.seed_rc : 0);
  product();
  finish_sums_kernel<RNG><<<(nz + 255) / 256, 256>>>(a.zacc, a.z, nz, a.ts_k, 0, 0, a.ts_k ? a.seed_t : 0, 0);
}
template <class RNG>
void software(bool qk, const Args& a) {
  if (qk) { qk_software_kernel<RNG><<<dim3(a.N / 32, a.G, a.h), 128, QK_SMEM>>>(a); return; }
  finish<RNG>(a, [&] { pv_software_kernel<RNG><<<dim3(4 * ((a.K / 32 + a.KC - 1) / a.KC), a.G, a.h), 128, pv_smem_bytes(a.M)>>>(a); });
}
template <class RNG, bool TRUNCATE, int N_STAGES>
void limbs(bool qk, const Args& a) {
  if (qk) { qk_limb_kernel<RNG, TRUNCATE><<<dim3(a.N / 32, a.G, a.h), 128, qk_limb_smem_bytes(a.M)>>>(a); return; }
  finish<RNG>(a, [&] { pv_limb_kernel<RNG, N_STAGES><<<dim3(4 * ((a.K / 32 + a.KC - 1) / a.KC), a.G, a.h), 128, pv_limb_smem_bytes(a.M, N_STAGES)>>>(a); });
}
template <class Kernel> void allow_smem(Kernel* k, int bytes) { check(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)); }

// Steps of 32 columns per block of the PV kernels: at most 8, and at least 512 blocks
int pv_steps(long long K, long long G) {
  const long long n = K / 32;
  int kc = 8;
  while (kc > 1 && (n < kc || 4 * ((n + kc - 1) / kc) * G < 512)) kc >>= 1;
  return kc;
}

template <int N_STAGES>
void run(bool qk, const char* model, long long M, int prompt) {
  const long long G = 8, D = 128, S = prompt + 32, K = qk ? D : S, N = qk ? S : D, nx = G * M * K, ny = G * K * N, nz = G * M * N;
  Buffer<int64_t> X(2 * nx), Y(2 * ny), Z(2 * nz), Z_limb(2 * nz);
  Buffer<u64> zacc(2 * nz);
  shares(X, nx, 1); shares(Y, ny, 2);
  Args sw{X, Y, Z, zacc, 1, G, M, K, N, G * M * K, M * K, K, 1, G * K * N, K * N, qk ? 1 : N, qk ? K : 1, 3, 4, 5, 6, 1, 16, qk ? 16 : 0, qk ? 5793 : 0, qk ? 1 : pv_steps(K, G)};
  Args sw_no_truncation = sw;
  sw_no_truncation.ts_k = sw_no_truncation.ts_k2 = 0; sw_no_truncation.cmul = 0;
  Args la = sw, la_no_truncation = sw_no_truncation;
  la.z = la_no_truncation.z = Z_limb;
  if (!qk) la.KC = la_no_truncation.KC = std::max(2, sw.KC);
  const char* product = qk ? "QK" : "PV";
#if EXACT
  software<PhiloxStream>(qk, sw); limbs<PhiloxStream, true, N_STAGES>(qk, la);
  printf("%s,%s,%d: %d of %lld outputs differ\n", product, model, prompt, different(Z, Z_limb, 2 * nz, 0), 2 * nz);
#else
  const auto t = median_us({[&] { software<PhiloxStream>(qk, sw); }, [&] { software<PhiloxStream>(qk, sw_no_truncation); }, [&] { software<ZeroStream>(qk, sw_no_truncation); },
                            [&] { limbs<PhiloxStream, true, N_STAGES>(qk, la); }, [&] { limbs<PhiloxStream, false, N_STAGES>(qk, la_no_truncation); }, [&] { limbs<ZeroStream, false, N_STAGES>(qk, la_no_truncation); }}, 8, 30);
  printf("%s,%s,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n", product, model, prompt, t[0], t[3], t[4], t[5], std::max(0.0, t[0] - t[1]), std::max(0.0, t[0] - t[2]));
#endif
  fflush(stdout);
}
}  // namespace limb

int main() {
  using namespace limb;
  allow_smem(qk_software_kernel<PhiloxStream>, QK_SMEM); allow_smem(qk_software_kernel<ZeroStream>, QK_SMEM);
  allow_smem(pv_software_kernel<PhiloxStream>, pv_smem_bytes(8)); allow_smem(pv_software_kernel<ZeroStream>, pv_smem_bytes(8));
  allow_smem(qk_limb_kernel<PhiloxStream, true>, qk_limb_smem_bytes(8)); allow_smem(qk_limb_kernel<PhiloxStream, false>, qk_limb_smem_bytes(8)); allow_smem(qk_limb_kernel<ZeroStream, false>, qk_limb_smem_bytes(8));
  allow_smem(pv_limb_kernel<PhiloxStream, 1>, pv_limb_smem_bytes(8, 2)); allow_smem(pv_limb_kernel<ZeroStream, 1>, pv_limb_smem_bytes(8, 2));
  allow_smem(pv_limb_kernel<PhiloxStream, 2>, pv_limb_smem_bytes(8, 2)); allow_smem(pv_limb_kernel<ZeroStream, 2>, pv_limb_smem_bytes(8, 2));
  if (!EXACT) puts("product,model,prompt,software,latc,latc_no_truncation,latc_no_masks,truncation,masks");
  for (int model = 0; model < 2; ++model) {
    const char* name = model ? "Qwen3-14B" : "Llama-3-8B";
    for (int prompt = 128; prompt <= 4096; prompt *= 2) {
      run<1>(true, name, model ? 5 : 4, prompt);
      if (prompt == 128 || prompt == 512) run<2>(false, name, model ? 5 : 4, prompt); else run<1>(false, name, model ? 5 : 4, prompt);
    }
  }
}
