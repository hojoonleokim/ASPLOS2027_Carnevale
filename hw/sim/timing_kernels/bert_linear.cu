// Linear layers of BERT-Base with public weights: software kernel and kernel with 64-bit limb accumulation
#include "bert_main_kouter_tc_wgmma.cu"
#include "limb_accumulation.cuh"
#include <random>

MASKEDML_AES_ROOT_DEFINE

namespace limb {
using namespace nonllm_tc;

// B in shared memory: 3 stages of 64 columns of K in two halves of 32, each with 3 limb levels of 64 outputs
constexpr int STAGES = 3, LEVEL_BYTES = 2048, HALF_BYTES = 3 * LEVEL_BYTES, STAGE_BYTES = 2 * HALF_BYTES;

// Limbs 2 PAIR and 2 PAIR + 1 of eight values of A
template <int PAIR>
__device__ __forceinline__ void unpack_limbs(uint4 qa, uint4 qb, u32& even, u32& odd) {
  constexpr bool HIGH = PAIR >= 2;
  constexpr u32 sel = PAIR & 1 ? 0x7362 : 0x5140;
  const u32 p01 = __byte_perm(HIGH ? qa.y : qa.x, HIGH ? qa.w : qa.z, sel);
  const u32 p23 = __byte_perm(HIGH ? qb.y : qb.x, HIGH ? qb.w : qb.z, sel);
  even = __byte_perm(p01, p23, 0x5410);
  odd = __byte_perm(p01, p23, 0x7632);
}
template <int PAIR>
__device__ __forceinline__ void unpack_limbs(const PrefetchA& x0, const PrefetchA& x1, u32 (&even)[2][4], u32 (&odd)[2][4]) {
  unpack_limbs<PAIR>(x0.r0k0_a, x0.r0k0_b, even[0][0], odd[0][0]);
  unpack_limbs<PAIR>(x0.r1k0_a, x0.r1k0_b, even[0][1], odd[0][1]);
  unpack_limbs<PAIR>(x0.r0k1_a, x0.r0k1_b, even[0][2], odd[0][2]);
  unpack_limbs<PAIR>(x0.r1k1_a, x0.r1k1_b, even[0][3], odd[0][3]);
  unpack_limbs<PAIR>(x1.r0k0_a, x1.r0k0_b, even[1][0], odd[1][0]);
  unpack_limbs<PAIR>(x1.r1k0_a, x1.r1k0_b, even[1][1], odd[1][1]);
  unpack_limbs<PAIR>(x1.r0k1_a, x1.r0k1_b, even[1][2], odd[1][2]);
  unpack_limbs<PAIR>(x1.r1k1_a, x1.r1k1_b, even[1][3], odd[1][3]);
}

// 64 columns of A in two halves; behind the last column the second half is 0
__device__ __forceinline__ void load_a64(PrefetchA& x0, PrefetchA& x1, const int64_t* __restrict__ row0, const int64_t* __restrict__ row1, int k64, int k_tiles, int t) {
  const int first = k64 << 1;
  const int second = first + 1;
  const bool has_second = (second < k_tiles);
  load_prefetch_a(x0, row0, row1, first << 5, t);
  if (has_second) load_prefetch_a(x1, row0, row1, second << 5, t);
  else {
    x1.r0k0_a = make_uint4(0, 0, 0, 0); x1.r0k0_b = make_uint4(0, 0, 0, 0);
    x1.r1k0_a = make_uint4(0, 0, 0, 0); x1.r1k0_b = make_uint4(0, 0, 0, 0);
    x1.r0k1_a = make_uint4(0, 0, 0, 0); x1.r0k1_b = make_uint4(0, 0, 0, 0);
    x1.r1k1_a = make_uint4(0, 0, 0, 0); x1.r1k1_b = make_uint4(0, 0, 0, 0);
  }
}

// Limb i of A times LEVELS limbs of B. The MMAs alternate between two banks of accumulators, so that none waits for the one before.
#define LIMB_BANKS u32 (&lo0)[32], u32 (&lo1)[32], u32 (&hi0)[32], u32 (&hi1)[32]
template <int LEVELS>
__device__ __forceinline__ void mma_limb(LIMB_BANKS, int i, u32 (&a)[2][4], const uint64_t (&b)[3][2]) {
  fence_rA(a[0]); fence_rA(a[1]);
  wg_arrive();
  mma64_rs<64>(lo0, hi0, i, a[0], a[1], b[0][0], b[0][1]);
  if constexpr (LEVELS >= 2) mma64_rs<64>(lo1, hi1, i + 1, a[0], a[1], b[1][0], b[1][1]);
  if constexpr (LEVELS == 3) mma64_rs<64>(lo0, hi0, i + 2, a[0], a[1], b[2][0], b[2][1]);
  wg_commit();
}

// Waits for all MMAs but the last one; the operands of the next MMAs are not unpacked earlier, because registers are short
#define LIMB_WAIT_PINNED(c) \
  asm volatile("wgmma.wait_group.sync.aligned 1;\n" \
               : "+r"(x0.r0k0_a.c), "+r"(x0.r1k0_a.c), "+r"(x0.r0k1_a.c), "+r"(x0.r1k1_a.c), "+r"(x1.r0k0_a.c), "+r"(x1.r1k0_a.c), "+r"(x1.r0k1_a.c), "+r"(x1.r1k1_a.c) :: "memory")

// All products of 64 columns of K, from limb 7 of A to limb 0; loads the next 64 columns of A behind the last use of the present ones
template <int LEVELS>
__device__ __forceinline__ void mma_k64(LIMB_BANKS, u32 (&a)[3][2][4], PrefetchA& x0, PrefetchA& x1, int t, const int64_t* __restrict__ row0, const int64_t* __restrict__ row1,
                                        int k64, bool has_next, int k_tiles, const uint64_t (&b)[3][2]) {
  auto even_limb = [&](int i, u32 (&ra)[2][4]) __attribute__((always_inline)) {
    if constexpr (LEVELS == 3) mma_limb<3>(lo1, lo0, hi1, hi0, i, ra, b);
    else mma_limb<2>(lo0, lo1, hi0, hi1, i, ra, b);
  };
  unpack_limbs<3>(x0, x1, a[2], a[0]);
  mma_limb<1>(lo1, lo0, hi1, hi0, 7, a[0], b);
  wg_wait<1>();
  mma_limb<2>(lo0, lo1, hi0, hi1, 6, a[2], b);
  wg_wait<1>();
  unpack_limbs<2>(x0, x1, a[1], a[0]);
  mma_limb<LEVELS>(lo0, lo1, hi0, hi1, 5, a[0], b);
  wg_wait<1>();
  even_limb(4, a[1]);
  LIMB_WAIT_PINNED(x);
  unpack_limbs<1>(x0, x1, a[2], a[0]);
  mma_limb<LEVELS>(lo0, lo1, hi0, hi1, 3, a[0], b);
  wg_wait<1>();
  even_limb(2, a[2]);
  LIMB_WAIT_PINNED(z);
  unpack_limbs<0>(x0, x1, a[1], a[0]);
  mma_limb<LEVELS>(lo0, lo1, hi0, hi1, 1, a[0], b);
  if (has_next) load_a64(x0, x1, row0, row1, k64 + 1, k_tiles, t);
  wg_wait<1>();
  even_limb(0, a[1]);
  wg_wait<1>();
}

// 64 x 64 outputs of C = A W^T + bias + res. TRUNCATE: 32 rows of both shares, which are truncated; else 64 rows, of which the sums of one part of K are stored.
// The parameters are those of the software kernel.
template <class RNG, bool TRUNCATE>
__global__ void LIMB_LAUNCH_BOUNDS(128, 2)
linear_limb_kernel(const int64_t* __restrict__ A, const int8_t* __restrict__ W_pack, const int8_t* __restrict__ W_pack_lvl2, const int32_t* __restrict__ tile_lv2_slot,
                   unsigned long long* __restrict__ out, const int64_t* __restrict__ bias, const int64_t* __restrict__ res, int M, int K, int N, int splits,
                   int log2_div, unsigned long long seed_ts, const int64_t* __restrict__ sd, long long sbase) {
  constexpr size_t MASK_BYTES = ((static_cast<size_t>(mask_smem<RNG>::words) * sizeof(unsigned int) + 255ULL) & ~255ULL);
  MaskBlock<RNG> mblk;
  if constexpr (TRUNCATE) {
    if (sd) seed_ts = static_cast<unsigned long long>(sd[sbase]);
  }
  __shared__ int s_slots[2];
  __shared__ int s_has_lv2;
  __shared__ int s_has_lv2_zero;
  __shared__ uint32_t s_offset;
  __shared__ uint64_t s_desc[3];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int nt = blockIdx.y;
  const int n0 = nt * 64;
  const int half = M >> 1;
  const int k_tiles = K >> 5;
  const int k64_tiles = (k_tiles + 1) >> 1;
  const int k64_begin = (splits > 1) ? ((static_cast<int>(blockIdx.z) * k64_tiles) / splits) : 0;
  const int k64_end = (splits > 1) ? (((static_cast<int>(blockIdx.z) + 1) * k64_tiles) / splits) : k64_tiles;
  int m0, m1;
  if constexpr (TRUNCATE) {
    m0 = (blockIdx.x << 5) + (warp << 3) + g;
    m1 = m0 + half;
  } else {
    m0 = (blockIdx.x << 6) + (warp << 4) + g;
    m1 = m0 + 8;
  }
  unsigned long long* dst = (splits > 1) ? (out + (size_t)blockIdx.z * M * N) : out;
  if (k64_begin >= k64_end) {
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int col = n0 + (c << 3) + (t << 1);
      *reinterpret_cast<ulonglong2*>(dst + (long long)m0 * N + col) = make_ulonglong2(0, 0);
      *reinterpret_cast<ulonglong2*>(dst + (long long)m1 * N + col) = make_ulonglong2(0, 0);
    }
    return;
  }
  const int64_t* row0 = A + (long long)m0 * K;
  const int64_t* row1 = A + (long long)m1 * K;

  if (tid == 0) {
    uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(reinterpret_cast<uint8_t*>(maskedml_aes::maskedml_aes_sT) + MASK_BYTES));
    uint32_t pad = (256u - (address & 255u)) & 255u;
    const uint32_t offset = static_cast<uint32_t>(MASK_BYTES) + pad;
    s_offset = offset;
    int8_t* sB0 = reinterpret_cast<int8_t*>(reinterpret_cast<uint8_t*>(maskedml_aes::maskedml_aes_sT) + offset);
    const uint64_t db = make_desc_sw32(sB0);
    s_desc[0] = db;
    s_desc[1] = desc_add_bytes(db, static_cast<uint32_t>(LEVEL_BYTES));
    s_desc[2] = desc_add_bytes(db, static_cast<uint32_t>(2 * LEVEL_BYTES));
    int any = 0, none = 0;
    #pragma unroll
    for (int b = 0; b < 2; ++b) {
      int slot = -1;
      if (W_pack_lvl2 && tile_lv2_slot) slot = tile_lv2_slot[nt * 2 + b];
      s_slots[b] = slot;
      if (slot >= 0) any = 1;
      else none = 1;
    }
    s_has_lv2 = any;
    s_has_lv2_zero = (any && none) ? 1 : 0;
  }
  __syncthreads();

  u32 lo0[32], lo1[32], hi0[32], hi1[32];
  #pragma unroll
  for (int r = 0; r < 32; ++r) {
    lo0[r] = 0;
    lo1[r] = 0;
  }
  init_high_words<true>(hi0);
  init_high_words<true>(hi1, 64);
  int8_t* sB = reinterpret_cast<int8_t*>(reinterpret_cast<uint8_t*>(maskedml_aes::maskedml_aes_sT) + s_offset);

  // Copies 64 columns of the packed weights, 2 or 3 limb levels
  auto load_b2 = [&](int stage, int k64) __attribute__((always_inline)) {
    const int off16 = tid << 4;
    const int level = off16 >> 10;
    const int in_brick = off16 & 1023;
    const int k0 = k64 << 1;
    const int k1 = (k0 + 1 < k_tiles) ? (k0 + 1) : k0;
    int8_t* to = sB + stage * STAGE_BYTES;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int k = (h == 0) ? k0 : k1;
      int8_t* to_h = to + h * HALF_BYTES;
      #pragma unroll
      for (int b = 0; b < 2; ++b) {
        const int8_t* src = W_pack + ((size_t)(nt * 2 + b) * k_tiles + k) * 2048ULL;
        cp_async_16b_uncond(to_h + level * LEVEL_BYTES + b * 1024 + in_brick, src + off16);
      }
    }
  };
  auto load_b3 = [&](int stage, int k64) __attribute__((always_inline)) {
    load_b2(stage, k64);
    if (tid < 64) {
      const int k0 = k64 << 1;
      const int k1 = (k0 + 1 < k_tiles) ? (k0 + 1) : k0;
      int8_t* to = sB + stage * STAGE_BYTES;
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int k = (h == 0) ? k0 : k1;
        int8_t* to_h = to + h * HALF_BYTES;
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
          int8_t* to2 = to_h + 2 * LEVEL_BYTES + b * 1024 + (tid << 4);
          const int slot = s_slots[b];
          if (slot >= 0) {
            const int8_t* src = W_pack_lvl2 + ((size_t)slot * k_tiles + k) * 1024ULL;
            cp_async_16b_uncond(to2, src + (tid << 4));
          } else {
            *reinterpret_cast<uint4*>(to2) = make_uint4(0, 0, 0, 0);
          }
        }
      }
    }
  };

  PrefetchA x0, x1;
  u32 a[3][2][4];
  fence_regs(lo0);
  fence_regs(lo1);
  if (!(s_has_lv2 != 0)) {
    load_b2(0, k64_begin);
    load_a64(x0, x1, row0, row1, k64_begin, k_tiles, t);
    cp_async_commit();
    const int steps = k64_end - k64_begin;
    int stage = 0, next_stage = 1;
    #pragma unroll 1
    for (int step = 0; step < steps; ++step) {
      cp_async_wait<0>();
      __syncthreads();
      const bool has_next = (step + 1 < steps);
      if (has_next) {
        load_b2(next_stage, k64_begin + step + 1);
        cp_async_commit();
      }
      const uint32_t off = static_cast<uint32_t>(stage * STAGE_BYTES);
      const uint64_t b00 = desc_add_bytes(s_desc[0], off);
      const uint64_t b01 = desc_add_bytes(b00, static_cast<uint32_t>(HALF_BYTES));
      const uint64_t b10 = desc_add_bytes(s_desc[1], off);
      const uint64_t b11 = desc_add_bytes(b10, static_cast<uint32_t>(HALF_BYTES));
      mma_k64<2>(lo0, lo1, hi0, hi1, a, x0, x1, t, row0, row1, k64_begin + step, has_next, k_tiles, {{b00, b01}, {b10, b11}, {0, 0}});
      stage = next_stage;
      next_stage = (next_stage + 1 == STAGES) ? 0 : (next_stage + 1);
      #pragma unroll
      for (int r = 0; r < 32; ++r) { keep(hi0[r]); keep(hi1[r]); }
    }
  } else {
    load_b3(0, k64_begin);
    load_a64(x0, x1, row0, row1, k64_begin, k_tiles, t);
    cp_async_commit();
    const int steps = k64_end - k64_begin;
    int stage = 0, next_stage = 1;
    #pragma unroll 1
    for (int step = 0; step < steps; ++step) {
      cp_async_wait<0>();
      if (s_has_lv2_zero != 0) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      }
      __syncthreads();
      const bool has_next = (step + 1 < steps);
      if (has_next) {
        load_b3(next_stage, k64_begin + step + 1);
        cp_async_commit();
      }
      const uint32_t off = static_cast<uint32_t>(stage * STAGE_BYTES);
      const uint64_t b00 = desc_add_bytes(s_desc[0], off);
      const uint64_t b01 = desc_add_bytes(b00, static_cast<uint32_t>(HALF_BYTES));
      const uint64_t b10 = desc_add_bytes(s_desc[1], off);
      const uint64_t b11 = desc_add_bytes(b10, static_cast<uint32_t>(HALF_BYTES));
      const uint64_t b20 = desc_add_bytes(s_desc[2], off);
      const uint64_t b21 = desc_add_bytes(b20, static_cast<uint32_t>(HALF_BYTES));
      mma_k64<3>(lo0, lo1, hi0, hi1, a, x0, x1, t, row0, row1, k64_begin + step, has_next, k_tiles, {{b00, b01}, {b10, b11}, {b20, b21}});
      stage = next_stage;
      next_stage = (next_stage + 1 == STAGES) ? 0 : (next_stage + 1);
      #pragma unroll
      for (int r = 0; r < 32; ++r) { keep(hi0[r]); keep(hi1[r]); }
    }
  }
  cp_async_wait<0>();
  wg_wait<0>();
  fence_regs(lo0);
  fence_regs(lo1);
  #pragma unroll
  for (int r = 0; r < 32; ++r) {
    const u64 sum = ((static_cast<u64>(hi0[r]) << 32) | lo0[r]) + ((static_cast<u64>(hi1[r]) << 32) | lo1[r]);
    lo0[r] = static_cast<u32>(sum); hi0[r] = static_cast<u32>(sum >> 32);
  }
  auto sum = [&](int r) __attribute__((always_inline)) -> u64 { return ((u64)hi0[r] << 32) | lo0[r]; };

  if constexpr (TRUNCATE) {
    RNG st;
    #pragma unroll
    for (int cp = 0; cp < 4; ++cp) {
      const int c0 = cp << 1;
      const int c1 = c0 + 1;
      const int e0 = (c0 << 2) + 0, e1 = (c0 << 2) + 1;
      const int e2 = (c0 << 2) + 2, e3 = (c0 << 2) + 3;
      const int o0 = (c1 << 2) + 0, o1 = (c1 << 2) + 1;
      const int o2 = (c1 << 2) + 2, o3 = (c1 << 2) + 3;
      u64 z0_ea = sum(e0), z0_eb = sum(e1);
      u64 z1_ea = sum(e2), z1_eb = sum(e3);
      u64 z0_oa = sum(o0), z0_ob = sum(o1);
      u64 z1_oa = sum(o2), z1_ob = sum(o3);
      bm_ts_pair4<RNG>(&st, mblk, seed_ts, log2_div, m0, n0, N, cp, t, z0_ea, z1_ea, z0_eb, z1_eb, z0_oa, z1_oa, z0_ob, z1_ob);
      const int col_e = n0 + (c0 << 3) + (t << 1);
      const int col_o = n0 + (c1 << 3) + (t << 1);
      if (bias) {
        const longlong2 be = *reinterpret_cast<const longlong2*>(bias + col_e);
        const longlong2 bo = *reinterpret_cast<const longlong2*>(bias + col_o);
        z0_ea += static_cast<u64>(be.x); z0_eb += static_cast<u64>(be.y);
        z0_oa += static_cast<u64>(bo.x); z0_ob += static_cast<u64>(bo.y);
      }
      if (res) {
        const longlong2 r0e = *reinterpret_cast<const longlong2*>(res + (long long)m0 * N + col_e);
        const longlong2 r1e = *reinterpret_cast<const longlong2*>(res + (long long)m1 * N + col_e);
        const longlong2 r0o = *reinterpret_cast<const longlong2*>(res + (long long)m0 * N + col_o);
        const longlong2 r1o = *reinterpret_cast<const longlong2*>(res + (long long)m1 * N + col_o);
        z0_ea += static_cast<u64>(r0e.x); z0_eb += static_cast<u64>(r0e.y);
        z1_ea += static_cast<u64>(r1e.x); z1_eb += static_cast<u64>(r1e.y);
        z0_oa += static_cast<u64>(r0o.x); z0_ob += static_cast<u64>(r0o.y);
        z1_oa += static_cast<u64>(r1o.x); z1_ob += static_cast<u64>(r1o.y);
      }
      *reinterpret_cast<ulonglong2*>(dst + (long long)m0 * N + col_e) = make_ulonglong2(z0_ea, z0_eb);
      *reinterpret_cast<ulonglong2*>(dst + (long long)m1 * N + col_e) = make_ulonglong2(z1_ea, z1_eb);
      *reinterpret_cast<ulonglong2*>(dst + (long long)m0 * N + col_o) = make_ulonglong2(z0_oa, z0_ob);
      *reinterpret_cast<ulonglong2*>(dst + (long long)m1 * N + col_o) = make_ulonglong2(z1_oa, z1_ob);
      __syncwarp();
    }
  } else {
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int col = n0 + (c << 3) + (t << 1);
      const int r00 = (c << 2) + 0, r01 = (c << 2) + 1;
      const int r10 = (c << 2) + 2, r11 = (c << 2) + 3;
      u64 v0a = sum(r00), v0b = sum(r01);
      u64 v1a = sum(r10), v1b = sum(r11);
      if (bias) {
        const longlong2 bv = *reinterpret_cast<const longlong2*>(bias + col);
        if (m0 < half) { v0a += static_cast<u64>(bv.x); v0b += static_cast<u64>(bv.y); }
        if (m1 < half) { v1a += static_cast<u64>(bv.x); v1b += static_cast<u64>(bv.y); }
      }
      if (res) {
        const longlong2 rv0 = *reinterpret_cast<const longlong2*>(res + (long long)m0 * N + col);
        const longlong2 rv1 = *reinterpret_cast<const longlong2*>(res + (long long)m1 * N + col);
        v0a += static_cast<u64>(rv0.x); v0b += static_cast<u64>(rv0.y);
        v1a += static_cast<u64>(rv1.x); v1b += static_cast<u64>(rv1.y);
      }
      *reinterpret_cast<ulonglong2*>(dst + (long long)m0 * N + col) = make_ulonglong2(v0a, v0b);
      *reinterpret_cast<ulonglong2*>(dst + (long long)m1 * N + col) = make_ulonglong2(v1a, v1b);
    }
  }
}

// One launch, or several parts of K and the kernel of the software that adds and truncates them
template <class RNG>
void launch_limb(const BertMainKouterParams& p, unsigned long long* parts) {
  constexpr size_t smem = ((mask_smem<RNG>::words * sizeof(unsigned int) + 255ULL) & ~255ULL) + 256 + STAGES * STAGE_BYTES;
  static const bool ready = [] {
    check(cudaFuncSetAttribute(linear_limb_kernel<RNG, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 50));
    check(cudaFuncSetAttribute(linear_limb_kernel<NoDrawStream, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 50));
    return true;
  }();
  (void)ready;
  const dim3 grid(p.M / 64, p.N / 64, p.splitk);
  if (p.splitk == 1) {
    linear_limb_kernel<RNG, true><<<grid, 128, smem>>>(p.A, p.W_pack, p.W_pack_lvl2, p.tile_lv2_slot, reinterpret_cast<unsigned long long*>(p.C), p.bias, p.res,
                                                       p.M, p.K, p.N, 1, p.log2_div, p.seed_ts, p.device_seeds, p.seed_offset);
    return;
  }
  linear_limb_kernel<NoDrawStream, false><<<grid, 128, 256 + STAGES * STAGE_BYTES>>>(p.A, p.W_pack, p.W_pack_lvl2, p.tile_lv2_slot, parts, nullptr, nullptr,
                                                                                    p.M, p.K, p.N, p.splitk, 0, 0ULL, nullptr, 0);
  const int blocks = std::min((p.M / 2 * (p.N / 4) + 255) / 256, 4096);
  bert_main_fin_ts_kernel<RNG, 1><<<blocks, 256, mask_smem<RNG>::words * sizeof(unsigned int)>>>(parts, p.C, p.bias, p.res, p.M, p.N, p.splitk, p.log2_div,
                                                                                                p.seed_ts, p.device_seeds, p.seed_offset);
}

// tiles3: tiles of 32 outputs whose weights need a third limb level. The splits of K are the fastest ones of each kernel.
struct Layer { const char* name; int N, K; bool residual; int tiles3, splits_software, splits_limb; };

void run(const Layer& l) {
  const int M = 256, N = l.N, K = l.K, tiles = N / 32;
  std::mt19937_64 rng(42ULL + N + K);
  std::uniform_int_distribution<int64_t> two_levels(-32896, 32639), three_levels(-8000000, 8000000), small(-10000, 10000);
  std::vector<int64_t> w((size_t)N * K), b(N);
  std::vector<int32_t> slot(tiles, -1);
  for (auto& x : w) x = two_levels(rng);
  for (auto& x : b) x = small(rng);
  for (int i = 0; i < l.tiles3; ++i) {
    const int tile = (i * 7 + 1) % tiles;
    slot[tile] = i;
    for (int k = 0; k < K; ++k) w[(size_t)(tile * 32 + i) * K + k] = three_levels(rng);
  }
  Buffer<int64_t> A((size_t)M * K), W(w.size()), bias(N), res((size_t)M * N), out((size_t)M * N), expected((size_t)M * N);
  Buffer<int8_t> pack(bert_main_wpack_bytes(N, K)), pack2(bert_main_wpack_lvl2_bytes(l.tiles3, K));
  Buffer<int32_t> slots(tiles);
  Buffer<unsigned long long> parts((size_t)l.splits_limb * M * N);
  shares(A, (long long)M / 2 * K, 1); shares(res, (long long)M / 2 * N, 2);
  check(cudaMemcpy(W, w.data(), w.size() * 8, cudaMemcpyHostToDevice));
  check(cudaMemcpy(bias, b.data(), b.size() * 8, cudaMemcpyHostToDevice));
  check(cudaMemcpy(slots, slot.data(), slot.size() * 4, cudaMemcpyHostToDevice));
  bert_main_prep_w_mixed_launch(W, pack, pack2, slots, N, K, K, 1, 0);

  BertMainKouterParams p{};
  p.A = A; p.W_pack = pack; p.W_pack_lvl2 = pack2; p.tile_lv2_slot = slots; p.C = expected; p.bias = bias; p.res = l.residual ? (int64_t*)res : nullptr;
  p.M = M; p.K = K; p.N = N; p.log2_div = 16; p.seed_ts = 12345; p.splitk = l.splits_software;
  BertMainKouterParams q = p;
  q.C = out; q.splitk = l.splits_limb;
  const auto software = [&] { bert_main_kouter_tc_launch(p, 0); };
  const auto limb = [&] { launch_limb<PhiloxStream>(q, parts); };
  if (EXACT) {
    software(); limb();
    // If only one of the two kernels splits K, their truncations use the random numbers in different orders: the sum of the two shares may then differ by 1
    const bool same_masks = (l.splits_software > 1) == (l.splits_limb > 1);
    const int half = M / 2 * N;
    printf("%s: %d of %d outputs differ\n", l.name, different(expected, out, half, half, 0, ~0ULL, same_masks ? 0 : 1), half);
    return;
  }
  const auto time = [](const std::function<void()>& f) { return median_us({f}, 20, 100)[0]; };
  const double s0 = time(software), l0 = time(limb), l1 = time(limb), s1 = time(software);
  printf("%s,%.2f,%.2f\n", l.name, (s0 + s1) / 2, (l0 + l1) / 2);
}
}  // namespace limb

int main() {
  using namespace limb;
  maskedml_knob_set("MASKEDML_MASK_RNG", "philox");
  if (!EXACT) puts("layer,software,latc");
  run({"qkv", 2304, 768, false, 3, 1, 2});
  run({"output", 768, 768, true, 2, 1, 3});
  run({"up", 3072, 768, false, 3, 1, 1});
  run({"down", 768, 3072, true, 2, 8, 6});
}
