// PV and QK^T of the LLM prefill (H100)
#include <cuda_runtime.h>
#include <cstdint>

#include "llm_sw_common.cuh"
#include "aes_root.cuh"
#include "mask_stream.cuh"

namespace llmsw {
void llmsw_set_root_pv_kouter(const unsigned int* rk) {
  MASKEDML_AES_ROOT_INSTALL(rk);
}

template <class RNG> struct pv_r_pool {
  static const bool value = mask_block_words<RNG>::value == 16 && !mask_is_hwfifo<RNG>::value;
};
template <class RNG>
__device__ __forceinline__ void pv_draw_r4(u64 (&r)[4], unsigned int* pool, const MaskBlock<RNG>& mblk,
                                           u64 seed, long long tile, int tid) {
  if constexpr (pv_r_pool<RNG>::value) {
    mask_cta_fill<RNG, 8, 256>(pool, mblk, seed, static_cast<u64>(tile), 256);
    const uint4 a = *reinterpret_cast<const uint4*>(pool + tid * 8);
    const uint4 b = *reinterpret_cast<const uint4*>(pool + tid * 8 + 4);
    r[0] = (static_cast<u64>(a.y) << 32) | a.x;
    r[1] = (static_cast<u64>(a.w) << 32) | a.z;
    r[2] = (static_cast<u64>(b.y) << 32) | b.x;
    r[3] = (static_cast<u64>(b.w) << 32) | b.z;
  } else {
    RNG st;
    mask_init(&st, mblk, seed, static_cast<u64>(tile) * 256ULL + static_cast<u64>(tid), 0);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const u64 lo = curand(&st);
      const u64 hi = curand(&st);
      r[i] = (hi << 32) | lo;
    }
  }
}

template <class RNG, bool STRIDED>
__global__ void __launch_bounds__(256)
llmsw_pv_prep_v_tile_kernel(
    const int64_t* __restrict__ v0,
    const int64_t* __restrict__ v1,
    long long sv0, long long svg,
    int8_t* __restrict__ vp0_pack,
    int8_t* __restrict__ vp1_pack,
    long long groups, int Gk, int K, int N,
    u64 seed_r, const int64_t* __restrict__ seedp, int seed_idx) {
  MaskBlock<RNG> mblk;
  const u64 seed = seedp ? static_cast<u64>(seedp[seed_idx]) : seed_r;
  __shared__ alignas(16) int8_t sP0[8192];
  __shared__ alignas(16) int8_t sP1[8192];
  unsigned int* r_pool = nullptr;
  if constexpr (pv_r_pool<RNG>::value) {
    __shared__ alignas(16) unsigned int s_r[2048];
    r_pool = s_r;
  }

  const int n_tiles = N >> 5;
  const int k_tiles = K >> 5;
  const long long tiles_per_grp = static_cast<long long>(n_tiles) * k_tiles;
  const long long total_tiles = groups * tiles_per_grp;
  const int tid = threadIdx.x;
  const int kl0 = tid >> 4;          // 0..15
  const int nl_pair = (tid & 15) << 1; // 0, 2, ..., 30

  for (long long tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const long long grp = tile / tiles_per_grp;
    const int rem = static_cast<int>(tile - grp * tiles_per_grp);
    const int nt = rem / k_tiles;
    const int kt = rem - nt * k_tiles;

    long long grp_off = grp * static_cast<long long>(K) * N;

    const int n0 = (nt << 5) + nl_pair;
    u64 rm[4];
    pv_draw_r4<RNG>(rm, r_pool, mblk, seed, tile, tid);

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int kl = kl0 + (p << 4);
      const int k = (kt << 5) + kl;
      const long long src_off = grp_off + static_cast<long long>(k) * N + n0;
      const ulonglong2 q0 = *reinterpret_cast<const ulonglong2*>(v0 + src_off);
      const ulonglong2 q1 = *reinterpret_cast<const ulonglong2*>(v1 + src_off);
      const u64 u0_arr[2] = {q0.x, q0.y};
      const u64 u1_arr[2] = {q1.x, q1.y};
      #pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int nl = nl_pair + e;
        const u64 r = rm[2 * p + e];
        const u64 y0 = opaque_add_u64(u0_arr[e], r);
        const u64 y1 = opaque_sub_u64(u1_arr[e], r);
        int8_t b0[8], b1[8];
        decompose_balanced_s8<8>(static_cast<int64_t>(y0), b0);
        decompose_balanced_s8<8>(static_cast<int64_t>(y1), b1);
        const int off = swiz32_byte_off(nl, kl);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          sP0[(j << 10) + off] = b0[j];
          sP1[(j << 10) + off] = b1[j];
        }
      }
    }
    __syncthreads();

    const size_t base = static_cast<size_t>(tile) * 8192ULL;
    const uint4* src0 = reinterpret_cast<const uint4*>(sP0);
    const uint4* src1 = reinterpret_cast<const uint4*>(sP1);
    uint4* dst0 = reinterpret_cast<uint4*>(vp0_pack + base);
    uint4* dst1 = reinterpret_cast<uint4*>(vp1_pack + base);
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int idx16 = tid + (q << 8);
      dst0[idx16] = src0[idx16];
      dst1[idx16] = src1[idx16];
    }
    __syncthreads();
  }
}

template <class RNG>
__global__ void __launch_bounds__(256)
llmsw_qk_prep_k_tile_kernel(
    const int64_t* __restrict__ k0,
    const int64_t* __restrict__ k1,
    int8_t* __restrict__ kp0_pack,
    int8_t* __restrict__ kp1_pack,
    long long groups, int N, int K,
    u64 seed_r, const int64_t* __restrict__ seedp, int seed_idx) {
  MaskBlock<RNG> mblk;
  const u64 seed = seedp ? static_cast<u64>(seedp[seed_idx]) : seed_r;
  __shared__ alignas(16) int8_t sP0[8192];
  __shared__ alignas(16) int8_t sP1[8192];
  unsigned int* r_pool = nullptr;
  if constexpr (pv_r_pool<RNG>::value) {
    __shared__ alignas(16) unsigned int s_r[2048];
    r_pool = s_r;
  }

  const int n_tiles = N >> 5;
  const int k_tiles = K >> 5;
  const long long tiles_per_grp = static_cast<long long>(n_tiles) * k_tiles;
  const long long total_tiles = groups * tiles_per_grp;
  const int tid = threadIdx.x;
  const int nl0 = tid >> 4;            // 0..15
  const int kl_pair = (tid & 15) << 1; // 0, 2, ..., 30

  for (long long tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const long long grp = tile / tiles_per_grp;
    const int rem = static_cast<int>(tile - grp * tiles_per_grp);
    const int nt = rem / k_tiles;
    const int kt = rem - nt * k_tiles;
    const int k_base = (kt << 5) + kl_pair;
    u64 rm[4];
    pv_draw_r4<RNG>(rm, r_pool, mblk, seed, tile, tid);

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int nl = nl0 + (p << 4);
      const int n = (nt << 5) + nl;
      const long long idx0 = (grp * static_cast<long long>(N) + n) * static_cast<long long>(K) + k_base;
      const ulonglong2 q0 = *reinterpret_cast<const ulonglong2*>(k0 + idx0);
      const ulonglong2 q1 = *reinterpret_cast<const ulonglong2*>(k1 + idx0);
      const u64 u0_arr[2] = {q0.x, q0.y};
      const u64 u1_arr[2] = {q1.x, q1.y};
      #pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kl = kl_pair + e;
        const u64 r = rm[2 * p + e];
        const u64 y0 = opaque_add_u64(u0_arr[e], r);
        const u64 y1 = opaque_sub_u64(u1_arr[e], r);
        int8_t b0[8], b1[8];
        decompose_balanced_s8<8>(static_cast<int64_t>(y0), b0);
        decompose_balanced_s8<8>(static_cast<int64_t>(y1), b1);
        const int off = swiz32_byte_off(nl, kl);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          sP0[(j << 10) + off] = b0[j];
          sP1[(j << 10) + off] = b1[j];
        }
      }
    }
    __syncthreads();

    const size_t base = static_cast<size_t>(tile) * 8192ULL;
    const uint4* src0 = reinterpret_cast<const uint4*>(sP0);
    const uint4* src1 = reinterpret_cast<const uint4*>(sP1);
    uint4* dst0 = reinterpret_cast<uint4*>(kp0_pack + base);
    uint4* dst1 = reinterpret_cast<uint4*>(kp1_pack + base);
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int idx16 = tid + (q << 8);
      dst0[idx16] = src0[idx16];
      dst1[idx16] = src1[idx16];
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void issue_36pairs_rs16(
    u32 (&S)[8][8], const u32 (&rA)[8][4], uint64_t desc_b_base) {
  #pragma unroll
  for (int d = 0; d < 8; ++d) fence_regs(S[d]);

  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const uint64_t db = desc_add_bytes(desc_b_base, static_cast<uint32_t>(j * 512));
    wg_arrive();
    #pragma unroll
    for (int i = 0; i < 8 - j; ++i) {
      wgmma_64x16x32_u8s8_rs(S[i + j], rA[i], db, ScaleOut::One);
    }
    wg_commit();
  }
}

template <class RNG, int OP_MODE, bool STRIDED_A, bool NSWIZ = false>
__global__ void __launch_bounds__(128, 3)
llmsw_pv_kouter_exact_kernel(
    const int64_t* __restrict__ P_share,
    long long sp0, long long spg,
    const int8_t* __restrict__ V_pack,
    int64_t* __restrict__ Z_out,
    const int64_t* __restrict__ starts,
    int G, int Gk, int yrep, int M, int K, int N,
    int causal, u64 seed_s, const int64_t* __restrict__ seedp, int seed_idx) {
  MaskBlock<RNG> mblk;
  u64 seed = seed_s;
  if constexpr (OP_MODE == 0 || OP_MODE == 1) {
    if (seedp) seed = static_cast<u64>(seedp[seed_idx]);
  }

  constexpr int STAGES = 3;
  __shared__ alignas(256) int8_t sB[STAGES][4096];

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int t    = lane & 3;

  const int cta_m = NSWIZ ? ((M >> 6) - 1 - static_cast<int>(blockIdx.y)) : static_cast<int>(blockIdx.x);
  const int nt16  = NSWIZ ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.y);
  const int nt32  = nt16 >> 1;
  const int half_off = (nt16 & 1) << 9;
  const long long bi = static_cast<long long>(blockIdx.z);
  const long long hh = bi / G;
  const long long gq = bi - hh * G;
  const long long bj = hh * Gk + (gq / yrep);

  const int n0 = nt16 << 4;
  const int k_tiles = K >> 5;
  const int n_tiles = N >> 5;

  if (causal == 1) {
    const long long past = static_cast<long long>(N - M);
    bool dead = (static_cast<long long>(n0) >= past + static_cast<long long>(cta_m + 1) * 64);
    if (!dead && starts != nullptr) {
      long long lo = starts[bi];
      const long long bmin = past + static_cast<long long>(cta_m) * 64;
      if (lo > bmin) lo = bmin;
      if (lo < 0) lo = 0;
      lo &= ~15LL;
      dead = (static_cast<long long>(n0 + 16) <= lo);
    }
    if (dead) {
      if constexpr (OP_MODE == 0 || OP_MODE == 1) {
        int64_t* z_base = Z_out + bi * static_cast<long long>(M) * N;
        #pragma unroll
        for (int e = tid; e < 512; e += 128) {
          const int rr = e >> 3;
          const int cc = (e & 7) << 1;
          *reinterpret_cast<ulonglong2*>(
              z_base + static_cast<long long>((cta_m << 6) + rr) * N + n0 + cc) =
              make_ulonglong2(0ULL, 0ULL);
        }
      }
      return;
    }
  }

  int kt_beg = 0, kt_end = k_tiles;
  if (causal == 2) {
    const long long sv = starts ? starts[bi] : 0LL;
    causal_pv_ktile_bounds(cta_m, M, K, 64, 32, sv, starts != nullptr, kt_beg, kt_end);
  }
  const int n_steps = kt_end - kt_beg;

  const int m_r0 = (cta_m << 6) + (warp << 4) + g;
  const int m_r1 = m_r0 + 8;

  const int64_t* p_base = STRIDED_A
      ? (P_share + hh * sp0 + gq * spg)
      : (P_share + bi * static_cast<long long>(M) * K);
  const int64_t* row0_ptr = p_base + static_cast<long long>(m_r0) * K;
  const int64_t* row1_ptr = p_base + static_cast<long long>(m_r1) * K;
  const int8_t*  b_base   = V_pack + (static_cast<size_t>(bj) * n_tiles + nt32) * k_tiles * 8192ULL;

  const uint64_t desc_b_base = make_desc_sw32(sB[0]);

  auto load_sB = [&](int st_idx, int kt_abs) {
    int8_t* dst = sB[st_idx];
    const int8_t* src = b_base + static_cast<size_t>(kt_abs) * 8192ULL;
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int idx16 = tid + q * 128;          // 0..255 (256 * 16B = 4096B)
      const int limb  = idx16 >> 5;             // 0..7
      const int in_l  = (idx16 & 31) << 4;
      cp_async_16b_uncond(dst + limb * 512 + in_l, src + limb * 1024 + half_off + in_l);
    }
  };

  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < n_steps) load_sB(s, kt_beg + s);
    cp_async_commit();
  }

  PrefetchA pf;
  if (n_steps > 0) load_prefetch_a(pf, row0_ptr, row1_ptr, kt_beg << 5, t);

  u32 S[8][8];
  #pragma unroll
  for (int d = 0; d < 8; ++d) {
    #pragma unroll
    for (int r = 0; r < 8; ++r) S[d][r] = 0;
  }

  for (int step = 0; step < n_steps; ++step) {
    const int st = step % STAGES;
    const int next_step = step + (STAGES - 1);

    u32 rA[8][4];
    unpack_prefetch_to_rA(pf, rA);
    #pragma unroll
    for (int i = 0; i < 8; ++i) fence_rA(rA[i]);

    cp_async_wait<STAGES - 2>();
    __syncthreads();

    issue_36pairs_rs16(S, rA, desc_add_bytes(desc_b_base, static_cast<uint32_t>(st * 4096)));

    if (next_step < n_steps) load_sB(next_step % STAGES, kt_beg + next_step);
    cp_async_commit();
    if (step + 1 < n_steps) {
      load_prefetch_a(pf, row0_ptr, row1_ptr, (kt_beg + step + 1) << 5, t);
    }

    wg_wait<0>();
    #pragma unroll
    for (int d = 0; d < 8; ++d) fence_regs(S[d]);
  }

  int64_t* z_base = Z_out + bi * static_cast<long long>(M) * N;
  const long long fbase = bi * static_cast<long long>(M) * N;
  const int col00 = n0 + (t << 1);
  const long long offr0 = static_cast<long long>(m_r0) * N + col00;
  const long long offr1 = static_cast<long long>(m_r1) * N + col00;
  u64 v[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = horner_s32_to_u64(S[0][i], S[1][i], S[2][i], S[3][i],
                             S[4][i], S[5][i], S[6][i], S[7][i]);
  }

  if constexpr (OP_MODE == 0 || OP_MODE == 1) {
    RNG st;
    mask_init(&st, mblk, seed, static_cast<u64>(fbase + offr0), 0);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const u64 lo = curand(&st);
      const u64 hi = curand(&st);
      const u64 sm = (hi << 32) | lo;
      v[i] = OP_MODE == 0 ? opaque_add_u64(v[i], sm) : opaque_sub_u64(v[i], sm);
    }
  }

  #pragma unroll
  for (int c = 0; c < 2; ++c) {
    ulonglong2* const p0 = reinterpret_cast<ulonglong2*>(z_base + offr0 + (c << 3));
    ulonglong2* const p1 = reinterpret_cast<ulonglong2*>(z_base + offr1 + (c << 3));
    u64* const w = v + 4 * c;
    if constexpr (OP_MODE == 2) {
      const ulonglong2 prev0 = *p0;
      const ulonglong2 prev1 = *p1;
      w[0] = opaque_add_u64(prev0.x, w[0]);
      w[1] = opaque_add_u64(prev0.y, w[1]);
      w[2] = opaque_add_u64(prev1.x, w[2]);
      w[3] = opaque_add_u64(prev1.y, w[3]);
    }
    *p0 = make_ulonglong2(w[0], w[1]);
    *p1 = make_ulonglong2(w[2], w[3]);
    __syncwarp();
  }
}

// Host functions
bool llmsw_pv_kouter_supported(int M, int K, int N) {
  return M > 0 && (M % 64 == 0) && K > 0 && (K % 32 == 0) && K <= 8192 &&
         N > 0 && (N % 32 == 0);
}

int llmsw_pv_prep_only_launch(
    const int64_t* V, int8_t* vp0_pack, int8_t* vp1_pack,
    long long h, long long Gk, int K, int N,
    u64 seed_r, const int64_t* seedp, int seed_idx, cudaStream_t stream) {
  const long long groups = h * Gk;
  const long long nv = groups * static_cast<long long>(K) * N;
  const bool vec_ok =
      (K % 32 == 0) && (N % 32 == 0) &&
      ((((uintptr_t)V) | ((uintptr_t)(V + nv)) |
        ((uintptr_t)vp0_pack) | ((uintptr_t)vp1_pack)) & 15) == 0;
  if (!vec_ok) return -1;
  const long long total_tiles = groups * static_cast<long long>(N >> 5) * (K >> 5);
  const unsigned tile_blocks = static_cast<unsigned>(std::min(65535LL, total_tiles));
  MASKEDML_MASK_DISPATCH((
      llmsw_pv_prep_v_tile_kernel<RNGSEL, false>
          <<<tile_blocks, 256, mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
              V, V + nv, 0, 0, vp0_pack, vp1_pack, groups, static_cast<int>(Gk),
              K, N, seed_r, seedp, seed_idx)));
  return static_cast<int>(cudaGetLastError());
}

int llmsw_pv_passes_only_launch(
    const int64_t* P, const int8_t* vp0_pack, const int8_t* vp1_pack,
    int64_t* Z, const int64_t* starts,
    long long h, long long G, long long Gk, int M, int K, int N,
    int causal, u64 seed_s, const int64_t* seedp, int seed_idx,
    bool use_nswiz, cudaStream_t stream) {
  const int yrep = static_cast<int>(G / Gk);
  const long long entries = h * G;
  const long long np = entries * static_cast<long long>(M) * K;
  const long long nz = entries * static_cast<long long>(M) * N;

  if (use_nswiz) {
    dim3 grid(static_cast<unsigned>(N >> 4),
              static_cast<unsigned>(M >> 6),
              static_cast<unsigned>(entries));
    MASKEDML_MASK_DISPATCH((
        llmsw_pv_kouter_exact_kernel<RNGSEL, 1, false, true>
            <<<grid, 128, mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
                P, 0, 0, vp1_pack, Z + nz, starts,
                static_cast<int>(G), static_cast<int>(Gk), yrep, M, K, N,
                causal, seed_s, seedp, seed_idx + 1)));
    llmsw_pv_kouter_exact_kernel<NoDrawStream, 2, false, true><<<grid, 128, 0, stream>>>(
        P + np, 0, 0, vp0_pack, Z + nz, starts,
        static_cast<int>(G), static_cast<int>(Gk), yrep, M, K, N,
        causal, 0ULL, nullptr, 0);
    llmsw_pv_kouter_exact_kernel<NoDrawStream, 2, false, true><<<grid, 128, 0, stream>>>(
        P + np, 0, 0, vp1_pack, Z + nz, starts,
        static_cast<int>(G), static_cast<int>(Gk), yrep, M, K, N,
        causal, 0ULL, nullptr, 0);
    MASKEDML_MASK_DISPATCH((
        llmsw_pv_kouter_exact_kernel<RNGSEL, 0, false, true>
            <<<grid, 128, mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
                P, 0, 0, vp0_pack, Z, starts,
                static_cast<int>(G), static_cast<int>(Gk), yrep, M, K, N,
                causal, seed_s, seedp, seed_idx + 1)));
  } else {
    dim3 grid(static_cast<unsigned>(M >> 6),
              static_cast<unsigned>(N >> 4),
              static_cast<unsigned>(entries));
    MASKEDML_MASK_DISPATCH((
        llmsw_pv_kouter_exact_kernel<RNGSEL, 1, false, false>
            <<<grid, 128, mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
                P, 0, 0, vp1_pack, Z + nz, starts,
                static_cast<int>(G), static_cast<int>(Gk), yrep, M, K, N,
                causal, seed_s, seedp, seed_idx + 1)));
    llmsw_pv_kouter_exact_kernel<NoDrawStream, 2, false, false><<<grid, 128, 0, stream>>>(
        P + np, 0, 0, vp0_pack, Z + nz, starts,
        static_cast<int>(G), static_cast<int>(Gk), yrep, M, K, N,
        causal, 0ULL, nullptr, 0);
    llmsw_pv_kouter_exact_kernel<NoDrawStream, 2, false, false><<<grid, 128, 0, stream>>>(
        P + np, 0, 0, vp1_pack, Z + nz, starts,
        static_cast<int>(G), static_cast<int>(Gk), yrep, M, K, N,
        causal, 0ULL, nullptr, 0);
    MASKEDML_MASK_DISPATCH((
        llmsw_pv_kouter_exact_kernel<RNGSEL, 0, false, false>
            <<<grid, 128, mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
                P, 0, 0, vp0_pack, Z, starts,
                static_cast<int>(G), static_cast<int>(Gk), yrep, M, K, N,
                causal, seed_s, seedp, seed_idx + 1)));
  }
  return static_cast<int>(cudaGetLastError());
}

int llmsw_pv_kouter_exact_launch(
    const int64_t* P, const int64_t* V, int8_t* vp0_pack, int8_t* vp1_pack,
    int64_t* Z, const int64_t* starts,
    long long h, long long G, long long Gk, int M, int K, int N,
    int causal, u64 seed_r, u64 seed_s,
    const int64_t* seedp, int seed_idx, cudaStream_t stream) {
  if (!P || !V || !vp0_pack || !vp1_pack || !Z || !llmsw_pv_kouter_supported(M, K, N))
    return -1;
  if (Gk <= 0 || (G % Gk) != 0) return -1;
  int rc = llmsw_pv_prep_only_launch(V, vp0_pack, vp1_pack, h, Gk, K, N, seed_r, seedp, seed_idx, stream);
  if (rc != 0) return rc;
  const bool use_nswiz = (causal == 2) && (M >= 4096);
  return llmsw_pv_passes_only_launch(
      P, vp0_pack, vp1_pack, Z, starts, h, G, Gk, M, K, N, causal, seed_s, seedp, seed_idx, use_nswiz, stream);
}

int llmsw_qk_prep_only_launch(
    const int64_t* K_nm, int8_t* kp0_pack, int8_t* kp1_pack,
    long long h, long long Gk, int K, int N,
    u64 seed_r, const int64_t* seedp, int seed_idx, cudaStream_t stream) {
  const long long groups = h * Gk;
  const long long nk = groups * static_cast<long long>(N) * K;
  const bool vec_ok =
      (K % 32 == 0) && (N % 32 == 0) &&
      ((((uintptr_t)K_nm) | ((uintptr_t)(K_nm + nk)) |
        ((uintptr_t)kp0_pack) | ((uintptr_t)kp1_pack)) & 15) == 0;
  if (!vec_ok) return -1;
  const long long total_tiles = groups * static_cast<long long>(N >> 5) * (K >> 5);
  const unsigned tile_blocks = static_cast<unsigned>(std::min(65535LL, total_tiles));
  MASKEDML_MASK_DISPATCH((
      llmsw_qk_prep_k_tile_kernel<RNGSEL>
          <<<tile_blocks, 256, mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
              K_nm, K_nm + nk, kp0_pack, kp1_pack, groups, N, K, seed_r, seedp, seed_idx)));
  return static_cast<int>(cudaGetLastError());
}

int llmsw_qk_passes_only_launch(
    const int64_t* Q, const int8_t* kp0_pack, const int8_t* kp1_pack,
    int64_t* Z, const int64_t* starts,
    long long h, long long G, long long Gk, int M, int K, int N,
    int causal, u64 seed_s, const int64_t* seedp, int seed_idx, cudaStream_t stream) {
  return llmsw_pv_passes_only_launch(
      Q, kp0_pack, kp1_pack, Z, starts, h, G, Gk, M, K, N, causal, seed_s, seedp, seed_idx, false, stream);
}

int llmsw_qk_kouter_exact_launch(
    const int64_t* Q, const int64_t* K_nm, int8_t* kp0_pack, int8_t* kp1_pack,
    int64_t* Z, const int64_t* starts,
    long long h, long long G, long long Gk, int M, int K, int N,
    int causal, u64 seed_r, u64 seed_s,
    const int64_t* seedp, int seed_idx, cudaStream_t stream) {
  if (!Q || !K_nm || !kp0_pack || !kp1_pack || !Z || !llmsw_pv_kouter_supported(M, K, N))
    return -1;
  if (Gk <= 0 || (G % Gk) != 0) return -1;
  int rc = llmsw_qk_prep_only_launch(K_nm, kp0_pack, kp1_pack, h, Gk, K, N, seed_r, seedp, seed_idx, stream);
  if (rc != 0) return rc;
  return llmsw_qk_passes_only_launch(
      Q, kp0_pack, kp1_pack, Z, starts, h, G, Gk, M, K, N, causal, seed_s, seedp, seed_idx, stream);
}

}  // namespace llmsw

