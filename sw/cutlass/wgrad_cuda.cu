// Weight gradients of the convolutions, and product of two masked matrices (training)
#include <cuda_runtime.h>
#include <cstdint>
#include "trunc_ts.cuh"
#include "pini_core.cuh"
#include "aes_root.cuh"
#include "mask_stream.cuh"

using u64 = unsigned long long;

template <class RNG>
__device__ __forceinline__ u64 draw64(const MaskBlock<RNG>& mblk, u64 seed, u64 key) {
  RNG st;
  mask_init(&st, mblk, seed, key, 0);
  return ((u64)curand(&st) << 32) | curand(&st);
}

template <class RNG>
__global__ void wgrad_rhs_kernel(const int64_t* __restrict__ g, u64 seed_r,
                                 int64_t* __restrict__ rhs, int n, int Cout,
                                 long long L, long long gsn, long long gsc,
                                 long long gsh, long long gsw, int OW,
                                 const int64_t* __restrict__ sd, long long sbase) {
  MaskBlock<RNG> mblk;
  if (sd) seed_r = (u64)sd[sbase + 0];
  const long long NL = (long long)n * L, total = NL * 2 * Cout;
  for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
       idx < total; idx += (long long)gridDim.x * blockDim.x) {
    const long long k = idx / (2 * Cout);
    const int c2 = (int)(idx % (2 * Cout)), s = c2 / Cout, co = c2 % Cout;
    const long long i = k / L, l = k % L;
    const u64 v = (u64)g[(s * n + i) * gsn + co * gsc + (l / OW) * gsh + (l % OW) * gsw];
    const u64 rr = draw64<RNG>(mblk, seed_r, (u64)(k * Cout + co));
    rhs[idx] = (int64_t)(s == 0 ? v + rr : v - rr);
  }
}

template <class RNG, bool VEC>
__global__ void wgrad_rhs_grp8_kernel(const int64_t* __restrict__ g, u64 seed_r,
                                      int64_t* __restrict__ rhs, int n, int Cout,
                                      long long L, long long gsn, long long gsc,
                                      long long gsh, long long gsw, int OW,
                                      const int64_t* __restrict__ sd, long long sbase) {
  MaskBlock<RNG> mblk;
  if (sd) seed_r = (u64)sd[sbase + 0];
  const int C8 = Cout >> 3;
  const long long total = (long long)n * L * C8;
  for (long long grp = blockIdx.x * (long long)blockDim.x + threadIdx.x;
       grp < total; grp += (long long)gridDim.x * blockDim.x) {
    const long long k = grp / C8;
    const int co = (int)(grp % C8) << 3;
    const long long i = k / L, l = k % L;
    const int64_t* g0 = g + i * gsn + (l / OW) * gsh + (l % OW) * gsw + co * gsc;
    const int64_t* g1 = g0 + n * gsn;
    int64_t* r0 = rhs + k * (2 * Cout) + co;
    RNG st;
    mask_init(&st, mblk, seed_r, (u64)grp, 0);
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      const u64 ra = maskedml::pini::random_u64(&st);
      const u64 rb = maskedml::pini::random_u64(&st);
      u64 a0, b0, a1, b1;
      const ulonglong2 p = *reinterpret_cast<const ulonglong2*>(g0 + j);
      const ulonglong2 q = *reinterpret_cast<const ulonglong2*>(g1 + j);
      a0 = p.x; b0 = p.y; a1 = q.x; b1 = q.y;
      *reinterpret_cast<ulonglong2*>(r0 + j) = make_ulonglong2(
          maskedml::pini::pini_add_pin(a0, ra), maskedml::pini::pini_add_pin(b0, rb));
      *reinterpret_cast<ulonglong2*>(r0 + Cout + j) = make_ulonglong2(
          maskedml::pini::pini_sub_pin(a1, ra), maskedml::pini::pini_sub_pin(b1, rb));
    }
  }
}

template <class RNG, bool TS1>
__global__ void wgrad_fin_kernel(const int64_t* __restrict__ prod, u64 seed_m,
                                 int64_t* __restrict__ z, int splits,
                                 long long M, int Cout, int ts_k, u64 seed,
                                 const int64_t* __restrict__ sd, long long sbase) {
  MaskBlock<RNG> mblk;
  if (sd) { seed_m = (u64)sd[sbase + 1]; if (ts_k) seed = (u64)sd[sbase + 2]; }
  __shared__ u64 acc[8][32][4];
  const long long half = M * Cout;
  const int ex = threadIdx.x & 31, lane = threadIdx.x >> 5;
  const long long idx = blockIdx.x * 32LL + ex;
  const long long stride = 2 * M * 2 * Cout;
  u64 p00 = 0, p01 = 0, p10 = 0, p11 = 0;
  if (idx < half) {
    const long long m = idx / Cout;
    const int co = (int)(idx % Cout);
    for (int sp = lane; sp < splits; sp += 8) {
      const int64_t* base = prod + (long long)sp * stride;
      p00 += (u64)base[m * 2 * Cout + co];
      p01 += (u64)base[m * 2 * Cout + Cout + co];
      p10 += (u64)base[(M + m) * 2 * Cout + co];
      p11 += (u64)base[(M + m) * 2 * Cout + Cout + co];
    }
  }
  acc[lane][ex][0] = p00; acc[lane][ex][1] = p01;
  acc[lane][ex][2] = p10; acc[lane][ex][3] = p11;
  __syncthreads();
  if (lane != 0 || idx >= half) return;
  for (int l2 = 1; l2 < 8; ++l2) {
    p00 += acc[l2][ex][0]; p01 += acc[l2][ex][1];
    p10 += acc[l2][ex][2]; p11 += acc[l2][ex][3];
  }
  const long long m = idx / Cout;
  const int co = (int)(idx % Cout);
  RNG st;
  mask_init(&st, mblk, seed_m, (u64)idx, 0);
  const u64 mk = ((u64)curand(&st) << 32) | curand(&st);
  u64 z0 = maskedml::pini::pini_add_pin(p00, mk);
  u64 z1 = maskedml::pini::pini_pin_bar_u64(maskedml::pini::pini_sub_pin(p01, mk));
  z1 = maskedml::pini::pini_pin_bar_u64(maskedml::pini::pini_add_pin(z1, p10));
  z1 = maskedml::pini::pini_add_pin(z1, p11);
  const long long e = (long long)co * M + m;   // [Cout, Cin, KH, KW] flat
  if (ts_k) {
    RNG stt;
    mask_init(&stt, mblk, seed, (u64)e, 0);
    u64 q0, q1;
    ts::ts_biased(&stt, z0, z1, ts_k, &q0, &q1);
    z0 = q0; z1 = q1;
  }
  z[e] = (int64_t)z0;
  z[half + e] = (int64_t)z1;
}

static inline int wg_blocks(long long total) {
  const int threads = 256;
  long long b = (total + threads - 1) / threads;
  if (b > 65535) b = 65535;
  if (b < 1) b = 1;
  return (int)b;
}

void wgrad_rhs_launch(const int64_t* g, u64 seed_r, int64_t* rhs,
                      int n, int Cout, long long L, long long gsn,
                      long long gsc, long long gsh, long long gsw, int OW,
                      const int64_t* sd, long long sbase, cudaStream_t stream) {
  const bool vec = gsc == 1 && ((reinterpret_cast<uintptr_t>(g) & 15u) == 0u)
                   && gsn % 2 == 0 && gsh % 2 == 0 && gsw % 2 == 0;
  if (vec && Cout % 8 == 0) {
    const long long groups = (long long)n * L * (Cout / 8);
    MASKEDML_MASK_DISPATCH((wgrad_rhs_grp8_kernel<RNGSEL, true><<<wg_blocks(groups), 256,
                      mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
        g, seed_r, rhs, n, Cout, L, gsn, gsc, gsh, gsw, OW, sd, sbase)));
    return;
  }
  const long long total = (long long)n * L * 2 * Cout;
  MASKEDML_MASK_DISPATCH((
wgrad_rhs_kernel<RNGSEL><<<wg_blocks(total), 256,
                        mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
    g, seed_r, rhs, n, Cout, L, gsn, gsc, gsh, gsw, OW, sd, sbase)));
}

void wgrad_fin_launch(const int64_t* prod, u64 seed_m, int64_t* z,
                      int splits, long long M, int Cout, int ts_k, u64 seed,
                      const int64_t* sd, long long sbase, cudaStream_t stream) {
  const long long half = M * Cout;
  MASKEDML_MASK_DISPATCH((
wgrad_fin_kernel<RNGSEL, false><<<(unsigned)((half + 31) / 32), 256,
                        mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
    prod, seed_m, z, splits, M, Cout, ts_k, seed, sd, sbase)));
}

template <class RNG>
__global__ void pm_rhs_kernel(const int64_t* __restrict__ y, u64 seed_r,
                              int64_t* __restrict__ rhs, long long K, long long N,
                              long long ys, long long yk, long long yn,
                              const int64_t* __restrict__ sd, long long sbase) {
  MaskBlock<RNG> mblk;
  if (sd) seed_r = (u64)sd[sbase + 0];
  constexpr int G = mask_block_words<RNG>::value / 2;
  const long long total = K * N, groups = (total + G - 1) / G;
  for (long long grp = blockIdx.x * (long long)blockDim.x + threadIdx.x;
       grp < groups; grp += (long long)gridDim.x * blockDim.x) {
    RNG st;
    mask_init(&st, mblk, seed_r, (u64)grp, 0);
    long long k = (grp * G) / N, n = (grp * G) % N;
#pragma unroll
    for (int j = 0; j < G; ++j) {
      if (grp * G + j >= total) break;
      const u64 rr = maskedml::pini::random_u64(&st);
      const int64_t* src = y + k * yk + n * yn;
      int64_t* dst = rhs + k * 2 * N + n;
      dst[0] = (int64_t)maskedml::pini::pini_add_pin((u64)src[0], rr);
      dst[N] = (int64_t)maskedml::pini::pini_sub_pin((u64)src[ys], rr);
      if (++n == N) { n = 0; ++k; }
    }
  }
}

template <class RNG, bool TS1>
__global__ void pm_fin_kernel(const int64_t* __restrict__ P, u64 seed_s,
                              int64_t* __restrict__ z, long long M, long long N,
                              int ts_k, u64 seed_t,
                              const int64_t* __restrict__ sd, long long sbase) {
  MaskBlock<RNG> mblk;
  if (sd) { seed_s = (u64)sd[sbase + 1]; if (ts_k) seed_t = (u64)sd[sbase + 2]; }
  const long long half = M * N;
  for (long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x;
       e < half; e += (long long)gridDim.x * blockDim.x) {
    const long long m = e / N, n = e % N;
    const int64_t* p0 = P + m * 2 * N;
    const int64_t* p1 = P + half * 2 + m * 2 * N;
    RNG st;
    mask_init(&st, mblk, seed_s, (u64)e, 0);
    const u64 s = ((u64)curand(&st) << 32) | curand(&st);
    u64 z0 = maskedml::pini::pini_add_pin((u64)p0[n], s);
    u64 z1 = maskedml::pini::pini_pin_bar_u64(maskedml::pini::pini_sub_pin((u64)p0[N + n], s));
    z1 = maskedml::pini::pini_pin_bar_u64(maskedml::pini::pini_add_pin(z1, (u64)p1[n]));
    z1 = maskedml::pini::pini_add_pin(z1, (u64)p1[N + n]);
    if constexpr (TS1) {
      u64 q0, q1;
      ts::ts1_biased_st(&st, z0, z1, ts_k, &q0, &q1);
      z0 = q0; z1 = q1;
    } else if (ts_k) {
      RNG stt;
      mask_init(&stt, mblk, seed_t, (u64)e, 0);
      u64 q0, q1;
      ts::ts_biased(&stt, z0, z1, ts_k, &q0, &q1);
      z0 = q0; z1 = q1;
    }
    z[e] = (int64_t)z0;
    z[half + e] = (int64_t)z1;
  }
}

void pm_rhs_launch(const int64_t* y, unsigned long long seed_r, int64_t* rhs,
                   long long K, long long N, long long ys, long long yk,
                   long long yn, const int64_t* sd, long long sbase,
                   cudaStream_t stream) {
  const int threads = 256;
  auto grid = [&](int g) {                                    // g = elements per thread
    const long long blocks = ((K * N + g - 1) / g + threads - 1) / threads;
    return (unsigned)(blocks > 4096 ? 4096 : blocks);
  };
  MASKEDML_MASK_DISPATCH((
pm_rhs_kernel<RNGSEL><<<grid(mask_block_words<RNGSEL>::value / 2), threads,
                     mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
    y, seed_r, rhs, K, N, ys, yk, yn, sd, sbase)));
}

void pm_fin_launch(const int64_t* P, unsigned long long seed_s, int64_t* z,
                   long long M, long long N, int ts_k, unsigned long long seed_t,
                   const int64_t* sd, long long sbase, cudaStream_t stream) {
  const long long half = M * N;
  const int threads = 256;
  const long long blocks = (half + threads - 1) / threads;
  const unsigned grid = (unsigned)(blocks > 4096 ? 4096 : blocks);
  if (ts_k >= 1 && ts_k <= ts::TS1_MAX_K) {
  MASKEDML_MASK_DISPATCH((
pm_fin_kernel<RNGSEL, true><<<grid, threads,
                     mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
    P, seed_s, z, M, N, ts_k, seed_t, sd, sbase)));
    return;
  }
  MASKEDML_MASK_DISPATCH((
pm_fin_kernel<RNGSEL, false><<<grid, threads,
                     mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
    P, seed_s, z, M, N, ts_k, seed_t, sd, sbase)));
}

__global__ void wgrad_mm_kernel(const int64_t* __restrict__ x,
                                const int64_t* __restrict__ rhs,
                                int64_t* __restrict__ products,
                                int n, int Cin, int H, int W, int KH, int KW,
                                int OH, int OW, int ph, int pw, int sh, int sw,
                                int Cout2, long long kslice,
                                long long xsn, long long xsc, long long xsh,
                                long long xsw) {
  const long long M2 = 2LL * Cin * KH * KW, L = (long long)OH * OW;
  const long long M = M2 / 2;
  const int sp = blockIdx.z;
  const long long kbase = sp * kslice;
  const long long m0 = blockIdx.x * 64, j0 = blockIdx.y * 32;
  __shared__ int64_t sA[64][33];
  __shared__ int64_t sB[32][33];
  const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;   // 16x16
  u64 acc[4][2];
  #pragma unroll
  for (int a = 0; a < 4; ++a) { acc[a][0] = 0; acc[a][1] = 0; }
  int s_[4], ci_[4], kh_[4], kw_[4];
  #pragma unroll
  for (int h = 0; h < 4; ++h) {
    const long long row = m0 + ty + 16 * h;
    const long long mm = row % M;
    s_[h] = (int)(row / M);
    ci_[h] = (int)(mm / (KH * KW));
    const int r = (int)(mm % (KH * KW));
    kh_[h] = r / KW; kw_[h] = r % KW;
  }
  for (long long kt = 0; kt < kslice; kt += 32) {
    #pragma unroll
    for (int v = 0; v < 2; ++v) {
      const long long k = kbase + kt + tx + 16 * v;
      const bool kin = (kt + tx + 16 * v < kslice);
      int i = 0, oh = 0, ow = 0;
      if (kin) { i = (int)(k / L); const int l = (int)(k % L); oh = l / OW; ow = l % OW; }
      #pragma unroll
      for (int h = 0; h < 4; ++h) {
        const long long row = m0 + ty + 16 * h;
        int64_t a = 0;
        if (kin && row < M2) {
          const int hh = oh * sh + kh_[h] - ph, ww = ow * sw + kw_[h] - pw;
          if (hh >= 0 && hh < H && ww >= 0 && ww < W)
            a = x[(long long)(s_[h] * n + i) * xsn + ci_[h] * xsc
                  + hh * xsh + ww * xsw];
        }
        sA[ty + 16 * h][tx + 16 * v] = a;
      }
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h)
      #pragma unroll
      for (int v = 0; v < 2; ++v) {
        const long long k = kbase + kt + ty + 16 * h;
        const int j = (int)(j0 + tx + 16 * v);
        sB[ty + 16 * h][tx + 16 * v] =
            (kt + ty + 16 * h < kslice && j < Cout2) ? rhs[k * Cout2 + j] : 0;
      }
    __syncthreads();
    #pragma unroll
    for (int kk = 0; kk < 32; ++kk) {
      const u64 b0 = (u64)sB[kk][tx], b1 = (u64)sB[kk][tx + 16];
      #pragma unroll
      for (int h = 0; h < 4; ++h) {
        const u64 a = (u64)sA[ty + 16 * h][kk];
        acc[h][0] += a * b0; acc[h][1] += a * b1;
      }
    }
    __syncthreads();
  }
  int64_t* out = products + (long long)sp * M2 * Cout2;
  #pragma unroll
  for (int h = 0; h < 4; ++h) {
    const long long row = m0 + ty + 16 * h;
    if (row >= M2) continue;
    if (j0 + tx < Cout2)      out[row * Cout2 + j0 + tx] = (int64_t)acc[h][0];
    if (j0 + tx + 16 < Cout2) out[row * Cout2 + j0 + tx + 16] = (int64_t)acc[h][1];
  }
}

void wgrad_mm_launch(const int64_t* x, const int64_t* rhs, int64_t* products,
                     int n, int Cin, int H, int W, int KH, int KW, int OH,
                     int OW, int ph, int pw, int sh, int sw, int Cout2,
                     long long kslice, int splits,
                     long long xsn, long long xsc, long long xsh, long long xsw,
                     cudaStream_t stream) {
  const long long M2 = 2LL * Cin * KH * KW;
  dim3 grid((unsigned)((M2 + 63) / 64), (unsigned)((Cout2 + 31) / 32),
            (unsigned)splits);
  wgrad_mm_kernel<<<grid, 256, 0, stream>>>(
      x, rhs, products, n, Cin, H, W, KH, KW, OH, OW, ph, pw, sh, sw,
      Cout2, kslice, xsn, xsc, xsh, xsw);
}

MASKEDML_AES_ROOT_DEFINE
