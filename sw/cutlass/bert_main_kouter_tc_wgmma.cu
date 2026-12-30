// Linear layers of BERT (H100)
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

#include "nonllm_tc_common.cuh"
#include "bert_main_tc_api.cuh"

#include "aes_root.cuh"
#include "mask_stream.cuh"
#include "trunc_ts.cuh"

namespace nonllm_tc {
void maskedml_aes_set_root_bert_main(const unsigned int* rk) {
  MASKEDML_AES_ROOT_INSTALL(rk);
}

bool bert_main_supported(int M, int K, int N, int lvls) {
  return (lvls == 2 || lvls == 3) && M > 0 && (M % 64 == 0) &&
         K > 0 && (K % 32 == 0) && N > 0 && (N % 32 == 0);
}

struct BertMainScratch {
  unsigned long long* partial = nullptr;
  size_t partial_cap_bytes = 0;
};

static BertMainScratch g_bm_sk;

static unsigned long long* ensure_bm_partial_scratch(size_t need_bytes, cudaStream_t stream) {
  if (need_bytes <= g_bm_sk.partial_cap_bytes && g_bm_sk.partial != nullptr) {
    return g_bm_sk.partial;
  }
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
    (void)cudaGetLastError();
    return nullptr;
  }
  const size_t alloc_bytes = (need_bytes < (24ULL << 20)) ? (24ULL << 20) : need_bytes;
  if (g_bm_sk.partial) cudaFree(g_bm_sk.partial);
  if (cudaMalloc(&g_bm_sk.partial, alloc_bytes) != cudaSuccess) {
    g_bm_sk.partial = nullptr;
    g_bm_sk.partial_cap_bytes = 0;
    return nullptr;
  }
  g_bm_sk.partial_cap_bytes = alloc_bytes;
  return g_bm_sk.partial;
}

__global__ void bert_main_prep_w_mixed_kernel(
    const int64_t* __restrict__ W,
    int8_t* __restrict__ W_pack_01,
    int8_t* __restrict__ W_pack_2,
    const int32_t* __restrict__ tile_lv2_slot,
    int N, int K, long long swn, long long swk) {
  const int k_tiles = K >> 5;
  const long long total_elems = (long long)N * K;
  for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
       idx < total_elems; idx += (long long)gridDim.x * blockDim.x) {
    const int n = (int)(idx / K);
    const int k = (int)(idx % K);
    const int64_t w = W[(long long)n * swn + (long long)k * swk];
    int8_t bl[3];
    decompose_balanced_s8<3>(w, bl);
    const int nt = n >> 5, nl = n & 31;
    const int kt = k >> 5, kl = k & 31;
    const size_t base = ((size_t)nt * k_tiles + kt) * 2048ULL;
    const int off = swiz32_byte_off(nl, kl);
    W_pack_01[base + 0 * 1024 + off] = bl[0];
    W_pack_01[base + 1 * 1024 + off] = bl[1];
    if (W_pack_2 && tile_lv2_slot) {
      const int slot = tile_lv2_slot[nt];
      if (slot >= 0) {
        const size_t base2 = ((size_t)slot * k_tiles + kt) * 1024ULL;
        W_pack_2[base2 + off] = bl[2];
      }
    }
  }
}

__global__ void bert_main_pack_bcat_kernel(
    const int8_t* __restrict__ B_cat, int8_t* __restrict__ W_pack,
    int N, int K, int diagmerge) {
  const int k_tiles = K >> 5;
  const long long total_elems = (long long)N * K;
  for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
       idx < total_elems; idx += (long long)gridDim.x * blockDim.x) {
    const int n = (int)(idx / K);
    const int k = (int)(idx % K);
    int8_t b0, b1;
    if (!diagmerge) {
      b0 = B_cat[(long long)n * K + k];
      b1 = B_cat[(long long)(N + n) * K + k];
    } else {
      b1 = B_cat[(long long)n * (2LL * K) + k];
      b0 = B_cat[(long long)n * (2LL * K) + K + k];
    }
    const int nt = n >> 5, nl = n & 31;
    const int kt = k >> 5, kl = k & 31;
    const size_t base = ((size_t)nt * k_tiles + kt) * 2048ULL;
    const int off = swiz32_byte_off(nl, kl);
    W_pack[base + 0 * 1024 + off] = b0;
    W_pack[base + 1 * 1024 + off] = b1;
  }
}

void bert_main_prep_w_mixed_launch(const int64_t* W,
                                   int8_t* W_pack_01,
                                   int8_t* W_pack_2,
                                   const int32_t* tile_lv2_slot,
                                   int N, int K, long long swn, long long swk,
                                   cudaStream_t stream) {
  const long long total = (long long)N * K;
  int grid = (int)((total + 255) / 256);
  if (grid > 4096) grid = 4096;
  bert_main_prep_w_mixed_kernel<<<grid, 256, 0, stream>>>(
      W, W_pack_01, W_pack_2, tile_lv2_slot, N, K, swn, swk);
}

void bert_main_pack_bcat_launch(const int8_t* B_cat, int8_t* W_pack,
                                int N, int K, cudaStream_t stream) {
  const long long total = (long long)N * K;
  int grid = (int)((total + 255) / 256);
  if (grid > 4096) grid = 4096;
  bert_main_pack_bcat_kernel<<<grid, 256, 0, stream>>>(
      B_cat, W_pack, N, K, 0);
}

struct PrefetchA {
  uint4 r0k0_a, r0k0_b;
  uint4 r1k0_a, r1k0_b;
  uint4 r0k1_a, r0k1_b;
  uint4 r1k1_a, r1k1_b;
};

__device__ __forceinline__ void load_prefetch_a(
    PrefetchA& p, const int64_t* __restrict__ row0_ptr,
    const int64_t* __restrict__ row1_ptr, int k_base, int t) {
  const int k0 = k_base + (t << 2);
  const int k1 = k0 + 16;
  p.r0k0_a = *reinterpret_cast<const uint4*>(row0_ptr + k0);
  p.r0k0_b = *reinterpret_cast<const uint4*>(row0_ptr + k0 + 2);
  p.r1k0_a = *reinterpret_cast<const uint4*>(row1_ptr + k0);
  p.r1k0_b = *reinterpret_cast<const uint4*>(row1_ptr + k0 + 2);
  p.r0k1_a = *reinterpret_cast<const uint4*>(row0_ptr + k1);
  p.r0k1_b = *reinterpret_cast<const uint4*>(row0_ptr + k1 + 2);
  p.r1k1_a = *reinterpret_cast<const uint4*>(row1_ptr + k1);
  p.r1k1_b = *reinterpret_cast<const uint4*>(row1_ptr + k1 + 2);
}

__device__ __forceinline__ void unpack4_u64_to_8limbs(
    uint4 qa, uint4 qb,
    u32& l0, u32& l1, u32& l2, u32& l3,
    u32& l4, u32& l5, u32& l6, u32& l7) {
  const u32 p01_lo = __byte_perm(qa.x, qa.z, 0x5140);
  const u32 p01_hi = __byte_perm(qa.x, qa.z, 0x7362);
  const u32 p23_lo = __byte_perm(qb.x, qb.z, 0x5140);
  const u32 p23_hi = __byte_perm(qb.x, qb.z, 0x7362);
  l0 = __byte_perm(p01_lo, p23_lo, 0x5410);
  l1 = __byte_perm(p01_lo, p23_lo, 0x7632);
  l2 = __byte_perm(p01_hi, p23_hi, 0x5410);
  l3 = __byte_perm(p01_hi, p23_hi, 0x7632);

  const u32 q01_lo = __byte_perm(qa.y, qa.w, 0x5140);
  const u32 q01_hi = __byte_perm(qa.y, qa.w, 0x7362);
  const u32 q23_lo = __byte_perm(qb.y, qb.w, 0x5140);
  const u32 q23_hi = __byte_perm(qb.y, qb.w, 0x7362);
  l4 = __byte_perm(q01_lo, q23_lo, 0x5410);
  l5 = __byte_perm(q01_lo, q23_lo, 0x7632);
  l6 = __byte_perm(q01_hi, q23_hi, 0x5410);
  l7 = __byte_perm(q01_hi, q23_hi, 0x7632);
}

__device__ __forceinline__ void unpack_prefetch_to_rA_even(
    const PrefetchA& p, u32 (&r0)[4], u32 (&r2)[4], u32 (&r4)[4], u32 (&r6)[4]) {
  u32 d;
  unpack4_u64_to_8limbs(p.r0k0_a, p.r0k0_b, r0[0], d, r2[0], d, r4[0], d, r6[0], d);
  unpack4_u64_to_8limbs(p.r1k0_a, p.r1k0_b, r0[1], d, r2[1], d, r4[1], d, r6[1], d);
  unpack4_u64_to_8limbs(p.r0k1_a, p.r0k1_b, r0[2], d, r2[2], d, r4[2], d, r6[2], d);
  unpack4_u64_to_8limbs(p.r1k1_a, p.r1k1_b, r0[3], d, r2[3], d, r4[3], d, r6[3], d);
}

__device__ __forceinline__ void unpack_prefetch_to_rA_odd(
    const PrefetchA& p, u32 (&r1)[4], u32 (&r3)[4], u32 (&r5)[4], u32 (&r7)[4]) {
  u32 d;
  unpack4_u64_to_8limbs(p.r0k0_a, p.r0k0_b, d, r1[0], d, r3[0], d, r5[0], d, r7[0]);
  unpack4_u64_to_8limbs(p.r1k0_a, p.r1k0_b, d, r1[1], d, r3[1], d, r5[1], d, r7[1]);
  unpack4_u64_to_8limbs(p.r0k1_a, p.r0k1_b, d, r1[2], d, r3[2], d, r5[2], d, r7[2]);
  unpack4_u64_to_8limbs(p.r1k1_a, p.r1k1_b, d, r1[3], d, r3[3], d, r5[3], d, r7[3]);
}

__device__ __forceinline__ void unpack_prefetch_lv3_b0(
    const PrefetchA& p, u32 (&r0)[4], u32 (&r3)[4], u32 (&r6)[4]) {
  u32 d;
  unpack4_u64_to_8limbs(p.r0k0_a, p.r0k0_b, r0[0], d, d, r3[0], d, d, r6[0], d);
  unpack4_u64_to_8limbs(p.r1k0_a, p.r1k0_b, r0[1], d, d, r3[1], d, d, r6[1], d);
  unpack4_u64_to_8limbs(p.r0k1_a, p.r0k1_b, r0[2], d, d, r3[2], d, d, r6[2], d);
  unpack4_u64_to_8limbs(p.r1k1_a, p.r1k1_b, r0[3], d, d, r3[3], d, d, r6[3], d);
}

__device__ __forceinline__ void unpack_prefetch_lv3_b1(
    const PrefetchA& p, u32 (&r1)[4], u32 (&r4)[4], u32 (&r7)[4]) {
  u32 d;
  unpack4_u64_to_8limbs(p.r0k0_a, p.r0k0_b, d, r1[0], d, d, r4[0], d, d, r7[0]);
  unpack4_u64_to_8limbs(p.r1k0_a, p.r1k0_b, d, r1[1], d, d, r4[1], d, d, r7[1]);
  unpack4_u64_to_8limbs(p.r0k1_a, p.r0k1_b, d, r1[2], d, d, r4[2], d, d, r7[2]);
  unpack4_u64_to_8limbs(p.r1k1_a, p.r1k1_b, d, r1[3], d, d, r4[3], d, d, r7[3]);
}

__device__ __forceinline__ void unpack_prefetch_lv3_b2(
    const PrefetchA& p, u32 (&r2)[4], u32 (&r5)[4]) {
  u32 d;
  unpack4_u64_to_8limbs(p.r0k0_a, p.r0k0_b, d, d, r2[0], d, d, r5[0], d, d);
  unpack4_u64_to_8limbs(p.r1k0_a, p.r1k0_b, d, d, r2[1], d, d, r5[1], d, d);
  unpack4_u64_to_8limbs(p.r0k1_a, p.r0k1_b, d, d, r2[2], d, d, r5[2], d, d);
  unpack4_u64_to_8limbs(p.r1k1_a, p.r1k1_b, d, d, r2[3], d, d, r5[3], d, d);
}

__device__ __forceinline__ void issue_lv2_groupA_rs32(
    u32 (&S)[8][16], const u32 (&r0)[4], const u32 (&r2)[4],
    const u32 (&r4)[4], const u32 (&r6)[4], uint64_t db0, uint64_t db1) {
  wg_arrive();
  wgmma_64x32x32_u8s8_rs(S[0], r0, db0, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[1], r0, db1, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[2], r2, db0, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[3], r2, db1, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[4], r4, db0, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[5], r4, db1, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[6], r6, db0, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[7], r6, db1, ScaleOut::One);
  wg_commit();
}

__device__ __forceinline__ void issue_lv2_groupB_rs32(
    u32 (&S)[8][16], const u32 (&r1)[4], const u32 (&r3)[4],
    const u32 (&r5)[4], const u32 (&r7)[4], uint64_t db0, uint64_t db1) {
  wg_arrive();
  wgmma_64x32x32_u8s8_rs(S[1], r1, db0, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[2], r1, db1, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[3], r3, db0, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[4], r3, db1, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[5], r5, db0, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[6], r5, db1, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[7], r7, db0, ScaleOut::One);
  wg_commit();
}

__device__ __forceinline__ void issue_lv3_batch0_rs32(
    u32 (&S)[8][16], const u32 (&r0)[4], const u32 (&r3)[4], const u32 (&r6)[4],
    uint64_t db0, uint64_t db1, uint64_t db2) {
  wg_arrive();
  wgmma_64x32x32_u8s8_rs(S[0], r0, db0, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[1], r0, db1, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[2], r0, db2, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[3], r3, db0, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[4], r3, db1, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[5], r3, db2, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[6], r6, db0, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[7], r6, db1, ScaleOut::One);
  wg_commit();
}

__device__ __forceinline__ void issue_lv3_batch1_rs32(
    u32 (&S)[8][16], const u32 (&r1)[4], const u32 (&r4)[4], const u32 (&r7)[4],
    uint64_t db0, uint64_t db1, uint64_t db2) {
  wg_arrive();
  wgmma_64x32x32_u8s8_rs(S[1], r1, db0, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[2], r1, db1, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[3], r1, db2, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[4], r4, db0, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[5], r4, db1, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[6], r4, db2, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[7], r7, db0, ScaleOut::One);
  wg_commit();
}

__device__ __forceinline__ void issue_lv3_batch2_rs32(
    u32 (&S)[8][16], const u32 (&r2)[4], const u32 (&r5)[4],
    uint64_t db0, uint64_t db1, uint64_t db2) {
  wg_arrive();
  wgmma_64x32x32_u8s8_rs(S[2], r2, db0, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[3], r2, db1, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[4], r2, db2, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[5], r5, db0, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[6], r5, db1, ScaleOut::One);
  wgmma_64x32x32_u8s8_rs(S[7], r5, db2, ScaleOut::One);
  wg_commit();
}

template <class RNG>
__device__ __forceinline__ void bm_ts_pair4(
    RNG* st, const MaskBlock<RNG>& mblk,
    unsigned long long seed_ts, int log2_div,
    int m0, int n0, int N, int cp, int t,
    u64& z0_ea, u64& z1_ea, u64& z0_eb, u64& z1_eb,
    u64& z0_oa, u64& z1_oa, u64& z0_ob, u64& z1_ob) {
  if constexpr (!mask_is_nodraw<RNG>::value) {
    if (cp % (mask_block_words<RNG>::value / 4) == 0) {
      const int col_e = n0 + (cp << 4) + (t << 1);
      mask_init(st, mblk, seed_ts,
                (unsigned long long)m0 * (unsigned long long)N + (unsigned long long)col_e, 0);
    }
    ts::ts1_biased_st(st, z0_ea, z1_ea, log2_div, &z0_ea, &z1_ea);
    ts::ts1_biased_st(st, z0_eb, z1_eb, log2_div, &z0_eb, &z1_eb);
    ts::ts1_biased_st(st, z0_oa, z1_oa, log2_div, &z0_oa, &z1_oa);
    ts::ts1_biased_st(st, z0_ob, z1_ob, log2_div, &z0_ob, &z1_ob);
  }
}

template <class RNG, bool PERM8_TS, bool MIXED_LV3, bool ATOMIC_SK>
__global__ __launch_bounds__(128, 2)
void bert_main_kouter_sk1_kernel(
    const int64_t* __restrict__ A,
    const int8_t* __restrict__ W_pack,
    const int8_t* __restrict__ W_pack_lvl2,
    const int32_t* __restrict__ tile_lv2_slot,
    int64_t* __restrict__ C,
    const int64_t* __restrict__ bias,
    const int64_t* __restrict__ res,
    unsigned long long* __restrict__ sk_acc,
    unsigned int* __restrict__ tile_done,
    int M, int K, int N, int splits,
    int log2_div, unsigned long long seed_ts,
    const int64_t* __restrict__ sd, long long sbase) {
  constexpr int STAGES = 4;
  constexpr int B_LVLS = MIXED_LV3 ? 3 : 2;
  constexpr int SB_STAGE_BYTES = B_LVLS * 1024;

  MaskBlock<RNG> mblk;
  if constexpr (!mask_is_nodraw<RNG>::value) {
    if (sd) seed_ts = static_cast<unsigned long long>(sd[sbase]);
  }

  __shared__ alignas(256) int8_t sB[STAGES][B_LVLS][1024];

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int t    = lane & 3;

  const int Mhalf   = M >> 1;
  const int nt      = blockIdx.y;
  const int n0      = nt << 5;
  const int k_tiles = K >> 5;

  int kt_beg = 0;
  int kt_end = k_tiles;
  const int n_steps = kt_end - kt_beg;

  int m_r0, m_r1;
  m_r0 = (blockIdx.x << 5) + (warp << 3) + g;
  m_r1 = m_r0 + Mhalf;

  int lv2_slot = -1;
  if constexpr (MIXED_LV3) {
    if (W_pack_lvl2 && tile_lv2_slot) lv2_slot = tile_lv2_slot[nt];
  }
  const bool has_lv2 = (MIXED_LV3 && (lv2_slot >= 0));

  const int64_t* row0_ptr = A + (long long)m_r0 * K;
  const int64_t* row1_ptr = A + (long long)m_r1 * K;
  const int8_t*  b01_base = W_pack + (size_t)nt * k_tiles * 2048ULL;
  const int8_t*  b2_base  = has_lv2 ? (W_pack_lvl2 + (size_t)lv2_slot * k_tiles * 1024ULL) : nullptr;

  const uint64_t desc_b0_base = make_desc_sw32(sB[0][0]);
  const uint64_t desc_b1_base = make_desc_sw32(sB[0][1]);
  const uint64_t desc_b2_base = MIXED_LV3 ? make_desc_sw32(sB[0][B_LVLS - 1]) : 0ULL;

  const int b_byte_off = tid << 4;
  auto load_sB = [&](int st, int kt_abs) __attribute__((always_inline)) {
    cp_async_16b_uncond(&sB[st][0][0] + b_byte_off,
                        b01_base + (size_t)kt_abs * 2048ULL + b_byte_off);
    if constexpr (MIXED_LV3) {
      if (has_lv2 && tid < 64) {
        cp_async_16b_uncond(&sB[st][2][0] + b_byte_off,
                            b2_base + (size_t)kt_abs * 1024ULL + b_byte_off);
      }
    }
  };

  #pragma unroll
  for (int s = 0; s < STAGES - 2; ++s) {
    if (s < n_steps) load_sB(s, kt_beg + s);
    cp_async_commit();
  }

  PrefetchA pf;
  load_prefetch_a(pf, row0_ptr, row1_ptr, kt_beg << 5, t);

  u32 S[8][16];
  #pragma unroll
  for (int d = 0; d < 8; ++d) {
    #pragma unroll
    for (int r = 0; r < 16; ++r) S[d][r] = 0;
  }
  #pragma unroll
  for (int d = 0; d < 8; ++d) fence_regs(S[d]);

  u32 rA[8][4];
  int step = 0;
  do {
    const int st = step & (STAGES - 1);
    const int next_step = step + (STAGES - 2);
    const uint32_t st_off = static_cast<uint32_t>(st * SB_STAGE_BYTES);
    const uint64_t db0 = desc_add_bytes(desc_b0_base, st_off);
    const uint64_t db1 = desc_add_bytes(desc_b1_base, st_off);

    cp_async_wait<1>();
    __syncthreads();
    if (next_step < n_steps) load_sB(next_step & (STAGES - 1), kt_beg + next_step);
    cp_async_commit();

    if (!has_lv2) {
      unpack_prefetch_to_rA_even(pf, rA[0], rA[2], rA[4], rA[6]);
      fence_rA(rA[0]); fence_rA(rA[2]); fence_rA(rA[4]); fence_rA(rA[6]);
      issue_lv2_groupA_rs32(S, rA[0], rA[2], rA[4], rA[6], db0, db1);
      wg_wait<1>();

      unpack_prefetch_to_rA_odd(pf, rA[1], rA[3], rA[5], rA[7]);
      if (step + 1 < n_steps) {
        load_prefetch_a(pf, row0_ptr, row1_ptr, (kt_beg + step + 1) << 5, t);
      }
      fence_rA(rA[1]); fence_rA(rA[3]); fence_rA(rA[5]); fence_rA(rA[7]);
      issue_lv2_groupB_rs32(S, rA[1], rA[3], rA[5], rA[7], db0, db1);
      wg_wait<1>();
    } else if constexpr (MIXED_LV3) {
      const uint64_t db2 = desc_add_bytes(desc_b2_base, st_off);
      unpack_prefetch_lv3_b0(pf, rA[0], rA[3], rA[6]);
      fence_rA(rA[0]); fence_rA(rA[3]); fence_rA(rA[6]);
      issue_lv3_batch0_rs32(S, rA[0], rA[3], rA[6], db0, db1, db2);
      wg_wait<1>();

      unpack_prefetch_lv3_b1(pf, rA[1], rA[4], rA[7]);
      fence_rA(rA[1]); fence_rA(rA[4]); fence_rA(rA[7]);
      issue_lv3_batch1_rs32(S, rA[1], rA[4], rA[7], db0, db1, db2);
      wg_wait<1>();

      unpack_prefetch_lv3_b2(pf, rA[2], rA[5]);
      if (step + 1 < n_steps) {
        load_prefetch_a(pf, row0_ptr, row1_ptr, (kt_beg + step + 1) << 5, t);
      }
      fence_rA(rA[2]); fence_rA(rA[5]);
      issue_lv3_batch2_rs32(S, rA[2], rA[5], db0, db1, db2);
      wg_wait<1>();
    }
  } while (++step < n_steps);

  cp_async_wait<0>();
  wg_wait<0>();
  #pragma unroll
  for (int d = 0; d < 8; ++d) fence_regs(S[d]);

  u64 acc64_0[8], acc64_1[8];
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int r00 = (c << 2) + 0, r01 = (c << 2) + 1;
    const int r10 = (c << 2) + 2, r11 = (c << 2) + 3;
    acc64_0[(c << 1) + 0] = horner_s32_to_u64(
        S[0][r00], S[1][r00], S[2][r00], S[3][r00],
        S[4][r00], S[5][r00], S[6][r00], S[7][r00]);
    acc64_0[(c << 1) + 1] = horner_s32_to_u64(
        S[0][r01], S[1][r01], S[2][r01], S[3][r01],
        S[4][r01], S[5][r01], S[6][r01], S[7][r01]);
    acc64_1[(c << 1) + 0] = horner_s32_to_u64(
        S[0][r10], S[1][r10], S[2][r10], S[3][r10],
        S[4][r10], S[5][r10], S[6][r10], S[7][r10]);
    acc64_1[(c << 1) + 1] = horner_s32_to_u64(
        S[0][r11], S[1][r11], S[2][r11], S[3][r11],
        S[4][r11], S[5][r11], S[6][r11], S[7][r11]);
  }

  const int m0 = m_r0;
  const int m1 = m_r1;
  RNG ts_st;
  #pragma unroll
  for (int cp = 0; cp < 2; ++cp) {
    const int c_even = cp << 1;
    const int c_odd  = c_even + 1;
    const int base   = cp << 2;
    u64 z0_ea = acc64_0[base + 0], z0_eb = acc64_0[base + 1];
    u64 z1_ea = acc64_1[base + 0], z1_eb = acc64_1[base + 1];
    u64 z0_oa = acc64_0[base + 2], z0_ob = acc64_0[base + 3];
    u64 z1_oa = acc64_1[base + 2], z1_ob = acc64_1[base + 3];

    bm_ts_pair4<RNG>(
        &ts_st, mblk, seed_ts, log2_div, m0, n0, N, cp, t,
        z0_ea, z1_ea, z0_eb, z1_eb, z0_oa, z1_oa, z0_ob, z1_ob);

    const int col_e = n0 + (c_even << 3) + (t << 1);
    const int col_o = n0 + (c_odd  << 3) + (t << 1);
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
    *reinterpret_cast<ulonglong2*>(C + (long long)m0 * N + col_e) = make_ulonglong2(z0_ea, z0_eb);
    *reinterpret_cast<ulonglong2*>(C + (long long)m1 * N + col_e) = make_ulonglong2(z1_ea, z1_eb);
    *reinterpret_cast<ulonglong2*>(C + (long long)m0 * N + col_o) = make_ulonglong2(z0_oa, z0_ob);
    *reinterpret_cast<ulonglong2*>(C + (long long)m1 * N + col_o) = make_ulonglong2(z1_oa, z1_ob);
    __syncwarp();
  }
}

__global__ __launch_bounds__(128, 2)
void bert_main_kouter_splitk_kernel(
    const int64_t* __restrict__ A,
    const int8_t* __restrict__ W_pack,
    const int8_t* __restrict__ W_pack_lvl2,
    const int32_t* __restrict__ tile_lv2_slot,
    unsigned long long* __restrict__ partial,
    int M, int K, int N, int splits) {
  constexpr int STAGES = 4;
  __shared__ alignas(256) int8_t sB[STAGES][3][1024];

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int t    = lane & 3;

  const int nt = blockIdx.y;
  const int sp = blockIdx.z;
  const int n0 = nt << 5;
  const int k_tiles = K >> 5;
  const int kt_beg = (sp * k_tiles) / splits;
  const int kt_end = ((sp + 1) * k_tiles) / splits;

  const int m_r0 = (blockIdx.x << 6) + (warp << 4) + g;
  const int m_r1 = m_r0 + 8;

  unsigned long long* out_sp = partial + (size_t)sp * M * N;

  if (kt_beg >= kt_end) {
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int col0 = n0 + (c << 3) + (t << 1);
      *reinterpret_cast<ulonglong2*>(out_sp + (long long)m_r0 * N + col0) = make_ulonglong2(0, 0);
      *reinterpret_cast<ulonglong2*>(out_sp + (long long)m_r1 * N + col0) = make_ulonglong2(0, 0);
    }
    return;
  }

  const int lv2_slot = (W_pack_lvl2 && tile_lv2_slot) ? tile_lv2_slot[nt] : -1;
  const bool has_lv2 = (lv2_slot >= 0);

  const int64_t* row0_ptr = A + (long long)m_r0 * K;
  const int64_t* row1_ptr = A + (long long)m_r1 * K;
  const int8_t*  b_base   = W_pack + (size_t)nt * k_tiles * 2048ULL;
  const int8_t*  b2_base  = has_lv2 ? (W_pack_lvl2 + (size_t)lv2_slot * k_tiles * 1024ULL) : nullptr;

  const uint64_t desc_b0_base = make_desc_sw32(sB[0][0]);
  const uint64_t desc_b1_base = make_desc_sw32(sB[0][1]);
  const uint64_t desc_b2_base = make_desc_sw32(sB[0][2]);

  const int n_steps = kt_end - kt_beg;
  const int b_byte_off = tid << 4;
  auto load_sB = [&](int st, int kt_abs) __attribute__((always_inline)) {
    cp_async_16b_uncond(&sB[st][0][0] + b_byte_off, b_base + (size_t)kt_abs * 2048ULL + b_byte_off);
    if (has_lv2 && tid < 64) {
      cp_async_16b_uncond(&sB[st][2][0] + b_byte_off, b2_base + (size_t)kt_abs * 1024ULL + b_byte_off);
    }
  };

  #pragma unroll
  for (int s = 0; s < STAGES - 2; ++s) {
    if (s < n_steps) load_sB(s, kt_beg + s);
    cp_async_commit();
  }

  PrefetchA pf;
  load_prefetch_a(pf, row0_ptr, row1_ptr, kt_beg << 5, t);

  u32 S[8][16];
  #pragma unroll
  for (int d = 0; d < 8; ++d) {
    #pragma unroll
    for (int r = 0; r < 16; ++r) S[d][r] = 0;
  }
  #pragma unroll
  for (int d = 0; d < 8; ++d) fence_regs(S[d]);

  u32 rA[8][4];
  int step = 0;
  do {
    const int st = step & (STAGES - 1);
    const int next_step = step + (STAGES - 2);
    const uint32_t st_off = static_cast<uint32_t>(st * 3072);
    const uint64_t db0 = desc_add_bytes(desc_b0_base, st_off);
    const uint64_t db1 = desc_add_bytes(desc_b1_base, st_off);

    cp_async_wait<1>();
    __syncthreads();
    if (next_step < n_steps) load_sB(next_step & (STAGES - 1), kt_beg + next_step);
    cp_async_commit();

    if (!has_lv2) {
      unpack_prefetch_to_rA_even(pf, rA[0], rA[2], rA[4], rA[6]);
      fence_rA(rA[0]); fence_rA(rA[2]); fence_rA(rA[4]); fence_rA(rA[6]);
      issue_lv2_groupA_rs32(S, rA[0], rA[2], rA[4], rA[6], db0, db1);
      wg_wait<1>();

      unpack_prefetch_to_rA_odd(pf, rA[1], rA[3], rA[5], rA[7]);
      if (step + 1 < n_steps) load_prefetch_a(pf, row0_ptr, row1_ptr, (kt_beg + step + 1) << 5, t);
      fence_rA(rA[1]); fence_rA(rA[3]); fence_rA(rA[5]); fence_rA(rA[7]);
      issue_lv2_groupB_rs32(S, rA[1], rA[3], rA[5], rA[7], db0, db1);
      wg_wait<1>();
    } else {
      const uint64_t db2 = desc_add_bytes(desc_b2_base, st_off);
      unpack_prefetch_lv3_b0(pf, rA[0], rA[3], rA[6]);
      fence_rA(rA[0]); fence_rA(rA[3]); fence_rA(rA[6]);
      issue_lv3_batch0_rs32(S, rA[0], rA[3], rA[6], db0, db1, db2);
      wg_wait<1>();

      unpack_prefetch_lv3_b1(pf, rA[1], rA[4], rA[7]);
      fence_rA(rA[1]); fence_rA(rA[4]); fence_rA(rA[7]);
      issue_lv3_batch1_rs32(S, rA[1], rA[4], rA[7], db0, db1, db2);
      wg_wait<1>();

      unpack_prefetch_lv3_b2(pf, rA[2], rA[5]);
      if (step + 1 < n_steps) load_prefetch_a(pf, row0_ptr, row1_ptr, (kt_beg + step + 1) << 5, t);
      fence_rA(rA[2]); fence_rA(rA[5]);
      issue_lv3_batch2_rs32(S, rA[2], rA[5], db0, db1, db2);
      wg_wait<1>();
    }
  } while (++step < n_steps);

  cp_async_wait<0>();
  wg_wait<0>();
  #pragma unroll
  for (int d = 0; d < 8; ++d) fence_regs(S[d]);

  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int col0 = n0 + (c << 3) + (t << 1);
    const int r00 = (c << 2) + 0, r01 = (c << 2) + 1;
    const int r10 = (c << 2) + 2, r11 = (c << 2) + 3;
    u64 v0a = horner_s32_to_u64(S[0][r00], S[1][r00], S[2][r00], S[3][r00],
                                S[4][r00], S[5][r00], S[6][r00], S[7][r00]);
    u64 v0b = horner_s32_to_u64(S[0][r01], S[1][r01], S[2][r01], S[3][r01],
                                S[4][r01], S[5][r01], S[6][r01], S[7][r01]);
    u64 v1a = horner_s32_to_u64(S[0][r10], S[1][r10], S[2][r10], S[3][r10],
                                S[4][r10], S[5][r10], S[6][r10], S[7][r10]);
    u64 v1b = horner_s32_to_u64(S[0][r11], S[1][r11], S[2][r11], S[3][r11],
                                S[4][r11], S[5][r11], S[6][r11], S[7][r11]);
    *reinterpret_cast<ulonglong2*>(out_sp + (long long)m_r0 * N + col0) = make_ulonglong2(v0a, v0b);
    *reinterpret_cast<ulonglong2*>(out_sp + (long long)m_r1 * N + col0) = make_ulonglong2(v1a, v1b);
    __syncwarp();
  }
}

__device__ __forceinline__ unsigned int* bm_fin_pool() { __shared__ unsigned int pool[1024]; return pool; }

template <class RNG, int DRAW>
__global__ void bert_main_fin_ts_kernel(
    const unsigned long long* __restrict__ partial,
    int64_t* __restrict__ C,
    const int64_t* __restrict__ bias,
    const int64_t* __restrict__ res,
    int M, int N, int splits, int log2_div,
    unsigned long long seed_ts,
    const int64_t* __restrict__ sd, long long sbase) {
  MaskBlock<RNG> mblk;
  if constexpr (!mask_is_nodraw<RNG>::value) {
    if (sd) seed_ts = static_cast<unsigned long long>(sd[sbase]);
  }
  const int Mhalf = M >> 1;
  const long long n_groups = (long long)Mhalf * (N >> 2);
  const size_t sp_stride = (size_t)M * N;
  const size_t half_off  = (size_t)Mhalf * N;

  using GrpRNG = mask_group_t<RNG, 4>;
  auto gblk = mask_group_blk<GrpRNG, RNG>::get(mblk);

  for (long long gidx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
       gidx < n_groups; gidx += (long long)gridDim.x * blockDim.x) {
    const long long e0 = gidx << 2;
    const int col0 = bias ? static_cast<int>(e0 % N) : 0;
    u64 a0[4] = {0, 0, 0, 0};
    u64 a1[4] = {0, 0, 0, 0};
    for (int sp = 0; sp < splits; ++sp) {
      const unsigned long long* p0 = partial + (size_t)sp * sp_stride + e0;
      const unsigned long long* p1 = p0 + half_off;
      ulonglong2 u0a = *reinterpret_cast<const ulonglong2*>(p0);
      ulonglong2 u0b = *reinterpret_cast<const ulonglong2*>(p0 + 2);
      ulonglong2 u1a = *reinterpret_cast<const ulonglong2*>(p1);
      ulonglong2 u1b = *reinterpret_cast<const ulonglong2*>(p1 + 2);
      a0[0] += u0a.x; a0[1] += u0a.y; a0[2] += u0b.x; a0[3] += u0b.y;
      a1[0] += u1a.x; a1[1] += u1a.y; a1[2] += u1b.x; a1[3] += u1b.y;
    }

    if constexpr (DRAW == 2) {
      unsigned int* pool = bm_fin_pool();
      mask_cta_fill<RNG, 1, 1024>(pool, mblk, seed_ts, (unsigned long long)gidx >> 8, 1024);
      #pragma unroll
      for (int q = 0; q < 4; ++q) ts::ts1_biased(pool[threadIdx.x * 4 + q], a0[q], a1[q], log2_div, &a0[q], &a1[q]);
      __syncthreads();                                     // the next step overwrites the pool
    } else if constexpr (DRAW == 1 && !mask_is_nodraw<RNG>::value) {
      RNG st;
      mask_init(&st, mblk, seed_ts, (unsigned long long)e0, 0);
      #pragma unroll
      for (int q = 0; q < 4; ++q) ts::ts1_biased_st(&st, a0[q], a1[q], log2_div, &a0[q], &a1[q]);
    } else if constexpr (!mask_is_nodraw<RNG>::value) {
      GrpRNG st;
      mask_init_aligned(&st, gblk, seed_ts, (unsigned long long)e0);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
#ifdef MASKEDML_ENABLE_HWFIFO
        if constexpr (!std::is_same<RNG, HwFifoStream>::value) {
          if (q > 0) mask_next_index(&st, gblk, seed_ts, (unsigned long long)(e0 + q));
        }
#else
        if (q > 0) mask_next_index(&st, gblk, seed_ts, (unsigned long long)(e0 + q));
#endif
        u64 q0, q1;
        ts::ts_biased(&st, a0[q], a1[q], log2_div, &q0, &q1);
        a0[q] = q0; a1[q] = q1;
      }
    }

    if (bias) {
      longlong2 ba = *reinterpret_cast<const longlong2*>(bias + col0);
      longlong2 bb = *reinterpret_cast<const longlong2*>(bias + col0 + 2);
      a0[0] += (u64)ba.x; a0[1] += (u64)ba.y; a0[2] += (u64)bb.x; a0[3] += (u64)bb.y;
    }
    if (res) {
      const int64_t* r0 = res + e0;
      const int64_t* r1 = r0 + half_off;
      longlong2 r0a = *reinterpret_cast<const longlong2*>(r0);
      longlong2 r0b = *reinterpret_cast<const longlong2*>(r0 + 2);
      longlong2 r1a = *reinterpret_cast<const longlong2*>(r1);
      longlong2 r1b = *reinterpret_cast<const longlong2*>(r1 + 2);
      a0[0] += (u64)r0a.x; a0[1] += (u64)r0a.y; a0[2] += (u64)r0b.x; a0[3] += (u64)r0b.y;
      a1[0] += (u64)r1a.x; a1[1] += (u64)r1a.y; a1[2] += (u64)r1b.x; a1[3] += (u64)r1b.y;
    }

    *reinterpret_cast<ulonglong2*>(C + e0)                = make_ulonglong2(a0[0], a0[1]);
    *reinterpret_cast<ulonglong2*>(C + e0 + 2)            = make_ulonglong2(a0[2], a0[3]);
    *reinterpret_cast<ulonglong2*>(C + half_off + e0)     = make_ulonglong2(a1[0], a1[1]);
    *reinterpret_cast<ulonglong2*>(C + half_off + e0 + 2) = make_ulonglong2(a1[2], a1[3]);
  }
}

template <bool MIXED_LV3>
static inline int launch_bm_sw_1wg(const BertMainKouterParams& p, cudaStream_t stream) {
  const int sk = 1;
  dim3 grid(p.M / 64, p.N / 32, 1);
  unsigned long long* acc_ptr = nullptr;
  unsigned int* done_ptr      = nullptr;
  MASKEDML_MASK_DISPATCH((
      bert_main_kouter_sk1_kernel<RNGSEL, true, MIXED_LV3, false><<<
          grid, 128, mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
          p.A, p.W_pack, p.W_pack_lvl2, p.tile_lv2_slot, p.C, p.bias, p.res,
          acc_ptr, done_ptr, p.M, p.K, p.N, sk,
          p.log2_div, p.seed_ts, p.device_seeds, p.seed_offset)));
  return 2;
}

int bert_main_kouter_tc_launch(const BertMainKouterParams& p, cudaStream_t stream) {
  if (!bert_main_supported(p.M, p.K, p.N, 3)) return 0;
  // A truncation with one random word holds for shifts up to 29.
  if (p.log2_div < 1 || p.log2_div > ts::TS1_MAX_K) return 0;
  const bool has_mixed = (p.W_pack_lvl2 != nullptr && p.tile_lv2_slot != nullptr);
  const int k_tiles = p.K >> 5;
  int sk = (p.splitk > 0) ? p.splitk : bert_main_default_splitk(p.M, p.K, p.N);
  if (sk > k_tiles) sk = k_tiles;
  if (sk < 1) sk = 1;

  unsigned long long* partial = (sk > 1)
      ? ensure_bm_partial_scratch(bert_main_partial_bytes(p.M, p.N, sk), stream) : nullptr;
  if (partial == nullptr) {
    return has_mixed ? launch_bm_sw_1wg<true>(p, stream)
                     : launch_bm_sw_1wg<false>(p, stream);
  }

  dim3 grid(p.M / 64, p.N / 32, sk);
  bert_main_kouter_splitk_kernel<<<grid, 128, 0, stream>>>(
      p.A, p.W_pack, p.W_pack_lvl2, p.tile_lv2_slot, partial, p.M, p.K, p.N, sk);

  const long long n_groups = (long long)(p.M >> 1) * (p.N >> 2);
  int fin_grid = (int)((n_groups + 255) / 256);
  if (fin_grid > 4096) fin_grid = 4096;
  MASKEDML_MASK_DISPATCH((
      bert_main_fin_ts_kernel<RNGSEL, mask_block_words<RNGSEL>::value == 16 ? 2 : 1><<<
          fin_grid, 256, mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
          partial, p.C, p.bias, p.res, p.M, p.N, sk, p.log2_div,
          p.seed_ts, p.device_seeds, p.seed_offset)));
  return 2;
}

}  // namespace nonllm_tc

