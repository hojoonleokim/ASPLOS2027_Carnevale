// Attention products QK^T and PV of BERT-Base: software kernel and kernel with 64-bit limb accumulation
#include "bert_bmm_h64_tc_wgmma.cu"
#include "limb_accumulation.cuh"

MASKEDML_AES_ROOT_DEFINE

namespace limb {
using namespace nonllm_tc;

// Masks of the first terms for 64 x 16 outputs of a warpgroup
template <class RNG>
__device__ __forceinline__ void draw_masks(u64* __restrict__ to, const MaskBlock<RNG>& mblk, u64 seed, int i, int M, int N, int m0, int n0, int t) {
  typedef typename std::conditional<mask_philox_stream<RNG>::value, maskedml_philox::PhiloxStreamG<2, true>, mask_group_t<RNG, 8>>::type S8;
  const MaskBlock<S8> block = mask_group_blk<S8, RNG>::get(mblk);
  const int row = t >> 1;
  const int col = (t & 1) << 3;
  const u64 e = (static_cast<u64>(i) * static_cast<u64>(M) + static_cast<u64>(m0 + row)) * static_cast<u64>(N) + static_cast<u64>(n0 + col);
  S8 st;
  mask_init_aligned(&st, block, seed, e);
  #pragma unroll
  for (int c = 0; c < 8; ++c) {
    if (c > 0) bmm_next_index_guarded<RNG>(&st, block, seed, e + static_cast<u64>(c));
    to[row * 16 + col + c] = bmm_draw64(&st);
  }
}

// 64 rows and 64 columns of X, split into 8 limbs, to shared memory: 2 KB for each limb of the first 32 columns, then the same for the other 32,
// which are 0 behind the last column
template <bool SYNC>
__device__ __forceinline__ void load_a64(u8* __restrict__ sA, const int64_t* __restrict__ x, long long xsm, long long xsk, bool aligned, int m0, int k0, int K, int tid) {
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r4 = lane >> 3;
  const int k = (lane & 7) << 2;
  u8* first = sA;
  u8* second = sA + 16384;
  if (k0 + 32 < K) {
    u64 v0[4][4], v1[4][4];
    if (aligned) {
      #pragma unroll
      for (int b = 0; b < 4; ++b) {
        const int row = (warp << 4) + (b << 2) + r4;
        const int64_t* p0 = x + static_cast<long long>(m0 + row) * xsm + static_cast<long long>(k0 + k);
        const int64_t* p1 = p0 + 32;
        const ulonglong2 q00 = *reinterpret_cast<const ulonglong2*>(p0);
        const ulonglong2 q01 = *reinterpret_cast<const ulonglong2*>(p0 + 2);
        const ulonglong2 q10 = *reinterpret_cast<const ulonglong2*>(p1);
        const ulonglong2 q11 = *reinterpret_cast<const ulonglong2*>(p1 + 2);
        v0[b][0] = q00.x; v0[b][1] = q00.y; v0[b][2] = q01.x; v0[b][3] = q01.y;
        v1[b][0] = q10.x; v1[b][1] = q10.y; v1[b][2] = q11.x; v1[b][3] = q11.y;
      }
    } else {
      #pragma unroll
      for (int b = 0; b < 4; ++b) {
        const int row = (warp << 4) + (b << 2) + r4;
        const int64_t* p0 = x + static_cast<long long>(m0 + row) * xsm + static_cast<long long>(k0 + k) * xsk;
        const int64_t* p1 = p0 + 32LL * xsk;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          v0[b][c] = static_cast<u64>(p0[c * xsk]);
          v1[b][c] = static_cast<u64>(p1[c * xsk]);
        }
      }
    }
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int row = (warp << 4) + (b << 2) + r4;
      const int off = swiz32_byte_off(row, k);
      u32 l[8];
      transpose_4u64_to_8u32(v0[b], l);
      #pragma unroll
      for (int j = 0; j < 8; ++j) *reinterpret_cast<u32*>(first + j * 2048 + off) = l[j];
      transpose_4u64_to_8u32(v1[b], l);
      #pragma unroll
      for (int j = 0; j < 8; ++j) *reinterpret_cast<u32*>(second + j * 2048 + off) = l[j];
    }
  } else {
    u64 v0[4][4];
    if (aligned) {
      #pragma unroll
      for (int b = 0; b < 4; ++b) {
        const int row = (warp << 4) + (b << 2) + r4;
        const int64_t* p0 = x + static_cast<long long>(m0 + row) * xsm + static_cast<long long>(k0 + k);
        const ulonglong2 q00 = *reinterpret_cast<const ulonglong2*>(p0);
        const ulonglong2 q01 = *reinterpret_cast<const ulonglong2*>(p0 + 2);
        v0[b][0] = q00.x; v0[b][1] = q00.y; v0[b][2] = q01.x; v0[b][3] = q01.y;
      }
    } else {
      #pragma unroll
      for (int b = 0; b < 4; ++b) {
        const int row = (warp << 4) + (b << 2) + r4;
        const int64_t* p0 = x + static_cast<long long>(m0 + row) * xsm + static_cast<long long>(k0 + k) * xsk;
        #pragma unroll
        for (int c = 0; c < 4; ++c) v0[b][c] = static_cast<u64>(p0[c * xsk]);
      }
    }
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int row = (warp << 4) + (b << 2) + r4;
      const int off = swiz32_byte_off(row, k);
      u32 l[8];
      transpose_4u64_to_8u32(v0[b], l);
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        *reinterpret_cast<u32*>(first + j * 2048 + off) = l[j];
        *reinterpret_cast<u32*>(second + j * 2048 + off) = 0u;
      }
    }
  }
  if constexpr (SYNC) {
    __syncwarp();
    asm volatile("" ::: "memory");
  }
}

// Limb i of A times limbs j of B, i + j < 8, for 64 columns of K. The MMAs alternate between two banks of accumulators; ZERO: the second one starts at 0.
template <bool ZERO>
__device__ __forceinline__ void mma_ss(u32 (&lo0)[16], u32 (&lo1)[16], u32 (&hi0)[16], u32 (&hi1)[16], int i, uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1) {
  #pragma unroll
  for (int j = 0; j < 8 - i; ++j) {
    const uint64_t bj0 = desc_add_bytes(b0, j * 1024);
    const uint64_t bj1 = desc_add_bytes(b1, j * 1024);
    if ((j & 1) == 0) {
      mma64<32>(lo0, hi0, i + j, [&](u32* d) { wgmma_64x32x32_u8u8_ss(d, a0, bj0, ScaleOut::One); wgmma_64x32x32_u8u8_ss(d, a1, bj1, ScaleOut::One); });
    } else {
      const ScaleOut scale = (ZERO && i == 0 && j == 1) ? ScaleOut::Zero : ScaleOut::One;
      mma64<32>(lo1, hi1, i + j, [&](u32* d) { wgmma_64x32x32_u8u8_ss(d, a0, bj0, scale); wgmma_64x32x32_u8u8_ss(d, a1, bj1, ScaleOut::One); });
    }
  }
}

// All products of 64 columns of K with both operands in shared memory
template <bool ZERO>
__device__ __forceinline__ void mma_k64_ss(u32 (&lo0)[16], u32 (&lo1)[16], u32 (&hi0)[16], u32 (&hi1)[16], const u8* __restrict__ sA, const u8* __restrict__ sB0, const u8* __restrict__ sB1) {
  const uint64_t a0 = make_desc_sw32(sA);
  const uint64_t a1 = desc_add_bytes(a0, 16384);
  const uint64_t b0 = make_desc_sw32(sB0);
  const uint64_t b1 = make_desc_sw32(sB1);
  wg_arrive();
  #pragma unroll
  for (int i = 0; i < 8; ++i) mma_ss<ZERO>(lo0, lo1, hi0, hi1, i, desc_add_bytes(a0, i * 2048), desc_add_bytes(a1, i * 2048), b0, b1);
  wg_commit();
}

// The same with A in registers: a limb is loaded while the MMAs of the two limbs before it run
__device__ __forceinline__ void load_a(u32 (&a)[4], const u8* __restrict__ sA, int tid) {
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = (warp << 4) + (lane & 15);
  const int c16 = (lane >> 4);
  const void* p = sA + swiz32_16b_off(row, c16);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(p))) : "memory");
}
__device__ __forceinline__ void load_limb(u32 (&a)[2][4], const u8* __restrict__ sA, int limb, int tid) {
  load_a(a[0], sA + limb * 2048, tid);
  load_a(a[1], sA + 16384 + limb * 2048, tid);
  fence_rA(a[0]);
  fence_rA(a[1]);
}
template <int LIMB, int NEXT, bool ZERO, bool WAIT>
__device__ __forceinline__ void mma_rs(u32 (&lo0)[16], u32 (&lo1)[16], u32 (&hi0)[16], u32 (&hi1)[16], const u32 (&a)[2][4], u32 (&next)[2][4], const u8* __restrict__ sA, uint64_t b0, uint64_t b1, int tid) {
  wg_arrive();
  #pragma unroll
  for (int j = 0; j < 8 - LIMB; ++j) {
    const uint64_t bj0 = desc_add_bytes(b0, j * 1024);
    const uint64_t bj1 = desc_add_bytes(b1, j * 1024);
    if ((j & 1) == 0) {
      mma64<32>(lo0, hi0, LIMB + j, [&](u32* d) { wgmma_64x32x32_u8u8_rs(d, a[0], bj0, ScaleOut::One); wgmma_64x32x32_u8u8_rs(d, a[1], bj1, ScaleOut::One); });
    } else {
      const ScaleOut scale = (ZERO && j == 1) ? ScaleOut::Zero : ScaleOut::One;
      mma64<32>(lo1, hi1, LIMB + j, [&](u32* d) { wgmma_64x32x32_u8u8_rs(d, a[0], bj0, scale); wgmma_64x32x32_u8u8_rs(d, a[1], bj1, ScaleOut::One); });
    }
  }
  wg_commit();
  if constexpr (WAIT) wg_wait<2>();
  if constexpr (NEXT >= 0) load_limb(next, sA, NEXT, tid);
}
template <bool ZERO, bool AFTER_OTHERS, int SLOT>
__device__ __forceinline__ void mma_k64_rs(u32 (&lo0)[16], u32 (&lo1)[16], u32 (&hi0)[16], u32 (&hi1)[16], u32 (&a)[3][2][4], const u8* __restrict__ sA, const u8* __restrict__ sB0, const u8* __restrict__ sB1, int tid) {
  constexpr int S0 = SLOT % 3, S1 = (SLOT + 1) % 3, S2 = (SLOT + 2) % 3;
  const uint64_t b0 = make_desc_sw32(sB0);
  const uint64_t b1 = make_desc_sw32(sB1);
  load_limb(a[S0], sA, 4, tid);
  mma_rs<4, 5, ZERO, AFTER_OTHERS>(lo0, lo1, hi0, hi1, a[S0], a[S1], sA, b0, b1, tid);
  mma_rs<5, 3, false, AFTER_OTHERS>(lo0, lo1, hi0, hi1, a[S1], a[S2], sA, b0, b1, tid);
  mma_rs<3, 6, false, true>(lo0, lo1, hi0, hi1, a[S2], a[S0], sA, b0, b1, tid);
  mma_rs<6, 2, false, true>(lo0, lo1, hi0, hi1, a[S0], a[S1], sA, b0, b1, tid);
  mma_rs<2, 7, false, true>(lo0, lo1, hi0, hi1, a[S1], a[S2], sA, b0, b1, tid);
  mma_rs<7, 1, false, true>(lo0, lo1, hi0, hi1, a[S2], a[S0], sA, b0, b1, tid);
  mma_rs<1, 0, false, true>(lo0, lo1, hi0, hi1, a[S0], a[S1], sA, b0, b1, tid);
  mma_rs<0, -1, false, true>(lo0, lo1, hi0, hi1, a[S1], a[S2], sA, b0, b1, tid);
}

// Adds the second bank to the first one
__device__ __forceinline__ void add_banks(u32 (&lo0)[16], u32 (&lo1)[16], u32 (&hi0)[16], u32 (&hi1)[16]) {
  fence_regs(lo0);
  fence_regs(lo1);
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    keep(hi1[e]); keep(hi1[8 + e]);
    #pragma unroll
    for (int r = e; r < 16; r += 8) {
      const u64 sum = ((static_cast<u64>(hi0[r]) << 32) | lo0[r]) + ((static_cast<u64>(hi1[r]) << 32) | lo1[r]);
      lo0[r] = static_cast<u32>(sum); hi0[r] = static_cast<u32>(sum >> 32);
    }
  }
  #pragma unroll
  for (int e = 0; e < 8; ++e) { keep(hi0[e]); keep(hi0[8 + e]); }
}

// 64 x 16 outputs of each warpgroup. Two warpgroups hold A in registers, a single one leaves it in shared memory, in two stages.
// First pass: share 0 of X with both shares of Y (a new mask is added to one and subtracted from the other sum), second pass: share 1 of X.
// The parameters are those of the software kernel.
template <class RNG, int WARPGROUPS>
__global__ void LIMB_LAUNCH_BOUNDS(WARPGROUPS * 128, WARPGROUPS == 1 ? 2 : 1)
attention_limb_kernel(const int64_t* __restrict__ x, const int64_t* __restrict__ y, int64_t* __restrict__ out, int h, int G, int M, int K, int N,
                      long long xs0, long long xsg, long long xsm, long long xsk, long long ys0, long long ysg, long long ysk, long long ysn, int yrep,
                      u64 seed_r, u64 seed_s, const int64_t* __restrict__ device_seeds, int seed_offset, int fin_k, int fin_k2, long long cmul, u64 seed_t, u64 seed_t2) {
  MaskBlock<RNG> mblk;
  extern __shared__ __align__(256) u8 smem_raw[];
  u8* smem = smem_raw + bmm_mask_smem_off<RNG>();
  constexpr int THREADS = WARPGROUPS * 128;
  constexpr size_t MASK_BYTES = static_cast<size_t>(WARPGROUPS) * 8192ULL;
  constexpr int A_STAGES = WARPGROUPS == 1 ? 2 : 1;
  const int tid = threadIdx.x;
  const int wg = (WARPGROUPS == 2) ? (tid >> 7) : 0;
  const int t = tid & 127;
  const int m0_block = static_cast<int>(blockIdx.x) * (WARPGROUPS * 64);
  const int m0 = m0_block + (wg << 6);
  const int nt = static_cast<int>(blockIdx.y);
  const int n0 = nt * 16;
  const int i = static_cast<int>(blockIdx.z);
  const int bh = i / G;
  const int g = i - bh * G;

  const int k_tiles = K >> 5;
  const int steps = (k_tiles + 1) >> 1;
  if (0 >= steps) return;
  const int k_end = steps << 1;
  const int n_tiles = (k_end < k_tiles) ? k_end : k_tiles;
  const size_t b_all = static_cast<size_t>(n_tiles) * 8192ULL;
  const size_t b_bytes = (b_all < MASK_BYTES) ? MASK_BYTES : b_all;
  u8* sB = smem;
  u8* sAux = smem + b_bytes;
  u8* sA = smem + (b_bytes + MASK_BYTES) + wg * (A_STAGES * 32768);

  const int64_t* y0 = y + static_cast<long long>(bh) * ys0 + static_cast<long long>(g / yrep) * ysg;
  const int64_t* y1 = y0 + static_cast<long long>(h) * ys0;
  const bool y_aligned = (ysk == 1) && ((reinterpret_cast<uintptr_t>(y0) & 15ULL) == 0) && ((reinterpret_cast<uintptr_t>(y1) & 15ULL) == 0) && ((ysn & 1LL) == 0);
  const u64 sr = (device_seeds != nullptr) ? static_cast<u64>(device_seeds[seed_offset + 0]) : seed_r;
  bmm_prep_b_smem_range<RNG, THREADS>(sB, y0, y1, ysk, ysn, y_aligned, i, K, N, n0, 0, n_tiles, mblk, sr, tid);

  const int64_t* x0 = x + static_cast<long long>(bh) * xs0 + static_cast<long long>(g) * xsg;
  const bool aligned0 = (xsk == 1) && ((reinterpret_cast<uintptr_t>(x0) & 15ULL) == 0) && ((xsm & 1LL) == 0);
  load_a64<false>(sA, x0, xsm, xsk, aligned0, m0, 0, K, t);
  if constexpr (WARPGROUPS == 1) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

  // The accumulators of the first pass start at the masks
  u64* sAux_wg = reinterpret_cast<u64*>(sAux + wg * 8192);
  const u64 ss = device_seeds ? static_cast<u64>(device_seeds[seed_offset + 1]) : seed_s;
  draw_masks<RNG>(sAux_wg, mblk, ss, i, M, N, m0, n0, t);
  __syncthreads();
  u32 lo0[16], lo1[16], hi0[16], hi1[16];
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    int row, col;
    clayout_coord(t, e, row, col);
    const u64 s = sAux_wg[row * 16 + col];
    const u64 minus_s = opaque_sub_u64(0ULL, s);
    lo0[e] = static_cast<u32>(s);
    hi0[e] = static_cast<u32>(s >> 32);
    lo0[8 + e] = static_cast<u32>(minus_s);
    hi0[8 + e] = static_cast<u32>(minus_s >> 32);
  }
  __syncthreads();
  init_high_words<true>(hi1, 16);
  #pragma unroll
  for (int r = 0; r < 16; ++r) lo1[r] = 0u;

  const u8* sB1 = (n_tiles > 1) ? (sB + 8192) : sB;
  fence_regs(lo0);
  fence_regs(lo1);
  if constexpr (WARPGROUPS == 1) {
    mma_k64_ss<true>(lo0, lo1, hi0, hi1, sA, sB, sB1);
    #pragma unroll 1
    for (int step = 1; step < steps; ++step) {
      if (step >= 2) wg_wait<1>();
      const int k = step << 1;
      const u8* b0 = sB + k * 8192;
      const u8* b1 = (k + 1 < n_tiles) ? (b0 + 8192) : b0;
      u8* a = sA + (step & 1) * 32768;
      load_a64<false>(a, x0, xsm, xsk, aligned0, m0, k * 32, K, t);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncthreads();
      mma_k64_ss<false>(lo0, lo1, hi0, hi1, a, b0, b1);
    }
    if (steps >= 2) wg_wait<1>();
    const int64_t* x1 = x0 + static_cast<long long>(h) * xs0;
    const bool aligned1 = (xsk == 1) && ((reinterpret_cast<uintptr_t>(x1) & 15ULL) == 0) && ((xsm & 1LL) == 0);
    load_a64<false>(sA + (steps & 1) * 32768, x1, xsm, xsk, aligned1, m0, 0, K, t);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    wg_wait<0>();
  } else {
    u32 a[3][2][4];
    mma_k64_rs<true, false, 0>(lo0, lo1, hi0, hi1, a, sA, sB, sB1, t);
    if (steps > 1) {
      const u8* b0 = sB + 2 * 8192;
      const u8* b1 = (3 < n_tiles) ? (b0 + 8192) : b0;
      load_a64<true>(sA, x0, xsm, xsk, aligned0, m0, 2 * 32, K, t);
      mma_k64_rs<false, true, 2>(lo0, lo1, hi0, hi1, a, sA, b0, b1, t);
      if (steps > 2) {
        wg_wait<0>();
        #pragma unroll 1
        for (int step = 2; step < steps; ++step) {
          const int k = step << 1;
          const u8* b0 = sB + k * 8192;
          const u8* b1 = (k + 1 < n_tiles) ? (b0 + 8192) : b0;
          load_a64<true>(sA, x0, xsm, xsk, aligned0, m0, k * 32, K, t);
          mma_k64_rs<false, false, 0>(lo0, lo1, hi0, hi1, a, sA, b0, b1, t);
          wg_wait<0>();
        }
      }
    }
    const int64_t* x1 = x0 + static_cast<long long>(h) * xs0;
    const bool aligned1 = (xsk == 1) && ((reinterpret_cast<uintptr_t>(x1) & 15ULL) == 0) && ((xsm & 1LL) == 0);
    load_a64<true>(sA, x1, xsm, xsk, aligned1, m0, 0, K, t);
    wg_wait<0>();
  }
  add_banks(lo0, lo1, hi0, hi1);

  // Share 0 of the output is complete; the other sum continues
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    int row, col;
    clayout_coord(t, e, row, col);
    sAux_wg[row * 16 + col] = (static_cast<u64>(hi0[e]) << 32) | static_cast<u64>(lo0[e]);
  }
  u32 hi2[8];
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    lo0[e] = lo0[8 + e];
    lo0[8 + e] = 0u;
    lo1[e] = 0u;
    lo1[8 + e] = 0u;
    hi0[e] = hi0[8 + e];
    hi2[e] = 0u;
    keep(hi2[e]);
  }
  init_high_words<true>(hi2, 32);
  #pragma unroll
  for (int e = 0; e < 8; ++e) hi0[8 + e] = hi2[e];
  init_high_words<true>(hi1, 48);

  const int64_t* x1 = x0 + static_cast<long long>(h) * xs0;
  const bool aligned1 = (xsk == 1) && ((reinterpret_cast<uintptr_t>(x1) & 15ULL) == 0) && ((xsm & 1LL) == 0);
  fence_regs(lo0);
  fence_regs(lo1);
  if constexpr (WARPGROUPS == 1) {
    const int slot = steps & 1;
    mma_k64_ss<true>(lo0, lo1, hi0, hi1, sA + slot * 32768, sB, sB1);
    #pragma unroll 1
    for (int step = 1; step < steps; ++step) {
      if (step >= 2) wg_wait<1>();
      const int k = step << 1;
      const u8* b0 = sB + k * 8192;
      const u8* b1 = (k + 1 < n_tiles) ? (b0 + 8192) : b0;
      u8* a = sA + ((slot + step) & 1) * 32768;
      load_a64<false>(a, x1, xsm, xsk, aligned1, m0, k * 32, K, t);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncthreads();
      mma_k64_ss<false>(lo0, lo1, hi0, hi1, a, b0, b1);
    }
    wg_wait<0>();
  } else {
    u32 a[3][2][4];
    mma_k64_rs<true, false, 0>(lo0, lo1, hi0, hi1, a, sA, sB, sB1, t);
    if (steps > 1) {
      const u8* b0 = sB + 2 * 8192;
      const u8* b1 = (3 < n_tiles) ? (b0 + 8192) : b0;
      load_a64<true>(sA, x1, xsm, xsk, aligned1, m0, 2 * 32, K, t);
      mma_k64_rs<false, true, 2>(lo0, lo1, hi0, hi1, a, sA, b0, b1, t);
      if (steps > 2) {
        wg_wait<0>();
        #pragma unroll 1
        for (int step = 2; step < steps; ++step) {
          const int k = step << 1;
          const u8* b0 = sB + k * 8192;
          const u8* b1 = (k + 1 < n_tiles) ? (b0 + 8192) : b0;
          load_a64<true>(sA, x1, xsm, xsk, aligned1, m0, k * 32, K, t);
          mma_k64_rs<false, false, 0>(lo0, lo1, hi0, hi1, a, sA, b0, b1, t);
          wg_wait<0>();
        }
      }
    }
    wg_wait<0>();
  }
  add_banks(lo0, lo1, hi0, hi1);

  __syncthreads();
  u64* sZ1 = reinterpret_cast<u64*>(smem + wg * 8192);
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    const u64 a = (static_cast<u64>(hi0[e]) << 32) | static_cast<u64>(lo0[e]);
    const u64 b = (static_cast<u64>(hi0[8 + e]) << 32) | static_cast<u64>(lo0[8 + e]);
    int row, col;
    clayout_coord(t, e, row, col);
    sZ1[row * 16 + col] = opaque_add_u64(a, b);
  }
  __syncthreads();
  bmm_smem_ts_epilogue_wg<RNG>(sAux_wg, sZ1, mblk, out, h, G, M, N, i, m0, n0, fin_k, fin_k2, cmul, seed_t, seed_t2, device_seeds, seed_offset, t);
}

template <int WARPGROUPS>
void launch_limb(const BertBmmH64Params& p) {
  const auto kernel = attention_limb_kernel<PhiloxStream, WARPGROUPS>;
  const size_t masks = WARPGROUPS * 8192, smem = bmm_mask_smem_off<PhiloxStream>() + std::max<size_t>(p.K / 32 * 8192, masks) + masks + 65536;
  static const bool ready = [&] { check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 131072)); return true; }();
  (void)ready;
  kernel<<<dim3(p.M / (WARPGROUPS * 64), p.N / 16, p.h * p.G), WARPGROUPS * 128, smem>>>(p.x, p.y, p.out, p.h, p.G, p.M, p.K, p.N, p.xs0, p.xsg, p.xsm, p.xsk, p.ys0, p.ysg, p.ysk, p.ysn, 1,
      p.seed_r, p.seed_s, p.device_seeds, p.seed_offset, p.fin_k, p.fin_k2, p.cmul, p.seed_t, p.seed_t2);
}

template <int WARPGROUPS>
void run(const char* name, BertBmmH64Params p) {
  const long long n = p.h * p.G * p.M * p.N;
  Buffer<int64_t> expected(2 * n), out(2 * n);
  BertBmmH64Params q = p;
  p.out = expected; q.out = out;
  const auto software = [&] { bert_bmm_h64_tc_launch(p, 0); };
  const auto limb = [&] { launch_limb<WARPGROUPS>(q); };
  if (EXACT) {
    software(); limb();
    printf("%s: %d of %lld outputs differ\n", name, different(expected, out, 2 * n, 0), 2 * n);
    return;
  }
  const auto time = [](const std::function<void()>& f) { return median_us({f}, 20, 100)[0]; };
  const double s0 = time(software), l0 = time(limb), l1 = time(limb), s1 = time(software);
  printf("%s,%.2f,%.2f\n", name, (s0 + s1) / 2, (l0 + l1) / 2);
}
}  // namespace limb

int main() {
  using namespace limb;
  maskedml_knob_set("MASKEDML_MASK_RNG", "philox");
  Buffer<int64_t> qkv(2 * 128 * 2304), P(2 * 12 * 128 * 128), seeds(4);
  const int64_t seed[4] = {1, 2, 3, 4};
  shares(qkv, 128 * 2304, 1); shares(P, 12 * 128 * 128, 2);
  check(cudaMemcpy(seeds, seed, sizeof(seed), cudaMemcpyHostToDevice));
  if (!EXACT) puts("product,software,latc");
  BertBmmH64Params qk{};
  qk.x = qkv; qk.y = qkv + 768; qk.h = 1; qk.G = 12; qk.M = 128; qk.K = 64; qk.N = 128;
  qk.xs0 = 128 * 2304; qk.xsg = 64; qk.xsm = 2304; qk.xsk = 1; qk.ys0 = 128 * 2304; qk.ysg = 64; qk.ysk = 1; qk.ysn = 2304;
  qk.yrep = 1; qk.device_seeds = seeds; qk.fin_k = 16; qk.cmul = 8192; qk.fin_k2 = 16;
  run<2>("QK", qk);
  BertBmmH64Params pv{};
  pv.x = P; pv.y = qkv + 1536; pv.h = 1; pv.G = 12; pv.M = 128; pv.K = 128; pv.N = 64;
  pv.xs0 = 12 * 128 * 128; pv.xsg = 128 * 128; pv.xsm = 128; pv.xsk = 1; pv.ys0 = 128 * 2304; pv.ysg = 64; pv.ysk = 2304; pv.ysn = 1;
  pv.yrep = 1; pv.device_seeds = seeds; pv.fin_k = 16;
  run<1>("PV", pv);
}
