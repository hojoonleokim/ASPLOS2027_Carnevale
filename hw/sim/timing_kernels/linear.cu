// Linear layers of the LLMs with truncation, bias and residual addition: software kernel and kernel with 64-bit limb accumulation
#include <array>
#include <mutex>
#include <optional>
#include "llm_sw_common.cuh"
#include "limb_accumulation.cuh"
#include "aes_root.cuh"
#include "mask_stream.cuh"
#include "trunc_ts.cuh"
#include <cute/tensor.hpp>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>
#include <cutlass/arch/reg_reconfig.h>
#include "wgmma_limb_common.cuh"

// The software kernel: gemm_s8limb_wgmma.cu and gemm_s8limb_wgmma_tma.cu, linked by build.sh. Only Philox is used here
bool gemm_s8limb_wgmma_try(const int8_t* A, const int8_t* B, const int64_t* cconst, int64_t* C, const int64_t* bias, const int64_t* res, int M, int K, int N, int NL, int lvls, int log2_div, int Mhalf,
                           cudaStream_t stream, unsigned long long seed, const long long* seeds, long long seed_index);
struct WgLinArgs;
bool gemm_s8limb_wgmma_exec_chacha(const WgLinArgs&, int, int, cudaStream_t) { return false; }
bool gemm_s8limb_wgmma_exec_aes4k(const WgLinArgs&, int, int, cudaStream_t) { return false; }
void gemm_s8limb_wgmma_sk_set_root(const unsigned int*) {}
void gemm_s8limb_wgmma_chacha_set_root(const unsigned int*) {}
void gemm_s8limb_wgmma_aes4k_set_root(const unsigned int*) {}

namespace limb {
using namespace llmsw;
using namespace wgl;

// linear_limb_kernel: one thread block per SM, tiles of 64 rows (32 pairs of shares) x 2 NT columns, one after the other.
// Warpgroup 0 fills stages of 64 columns of K in shared memory: the TMA unit copies the weight limbs and the 64-bit words of A, the 128 threads split these words into 8 limb planes.
// Warpgroups 1 and 2 compute NT columns each, 15 limb pairs per stage (21 with three weight limbs).
// RS: A in registers, one limb of 64 columns at a time. Otherwise both operands are read from shared memory.
// The registers hold the 64-bit accumulators (NT / 2 low + NT / 2 high words per thread) from the first to the last MMA of a tile.
constexpr int KC = 64;                             // columns of K per stage
constexpr int KR = 32;                             // columns of K per unit of 64-bit words
constexpr uint32_t A_PLANE = 64u * KC;             // one limb of 64 rows x 64 columns
constexpr uint32_t A_STAGE = 8u * A_PLANE;         // all 8 limbs
constexpr uint32_t A_RAW   = 64u * KR * 8u;        // 64 rows x 32 columns as 64-bit words
constexpr uint32_t SM_MAX  = 232448u - 128u;       // shared memory of one SM without the barriers

template <int NT, int LVLS>
static auto make_tma_b(const int8_t* B, int N, int K) {
  using namespace cute;
  Tensor mB = make_tensor(make_gmem_ptr(B), make_shape(N, K, LVLS), make_stride((int64_t)K, Int<1>{}, (int64_t)N * K));
  auto s = tile_to_shape(GMMA::Layout_K_SW64_Atom<int8_t>{}, Shape<Int<NT>, Int<KC>, Int<LVLS>>{});
  return make_tma_copy(SM90_TMA_LOAD{}, mB, s);
}
// one copy = both shares of 32 rows, 32 columns of 64-bit words: [share][16 columns][row][128 bytes], swizzle of 128 bytes (the threads of 8 rows read 8 different bank groups)
static auto make_tma_a(const int64_t* A, int Mhalf, int K) {
  using namespace cute;
  Tensor mA = make_tensor(make_gmem_ptr(reinterpret_cast<const uint64_t*>(A)), make_shape(Mhalf, Int<16>{}, K / 16, 2), make_stride((int64_t)K, Int<1>{}, (int64_t)16, (int64_t)Mhalf * K));
  auto s = tile_to_shape(GMMA::Layout_K_SW128_Atom<uint64_t>{}, Shape<Int<32>, Int<16>, Int<KR / 16>, Int<2>>{});
  return make_tma_copy(SM90_TMA_LOAD{}, mA, s);
}
template <int NT, int LVLS> using TmaB_t = decltype(make_tma_b<NT, LVLS>(nullptr, 0, 0));
using TmaA_t = decltype(make_tma_a(nullptr, 0, 0));

__device__ __forceinline__ void fence_words(u32 (&a)[4]) { asm volatile("" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3]) :: "memory"); }

// 64-bit words of 64 rows x 32 columns -> 8 limb planes (rows of 64 bytes, swizzle of 64 bytes), half = 0 / 1: columns 0..31 / 32..63 of the stage.
// One thread: 16 columns of one row, 8 loads and 8 stores of 16 bytes (or, in two steps, stores of 8 bytes), all threads of a warp on different banks.
// Row order of the planes = order of the MMA result: rows 16w + g belong to share 0, rows 16w + 8 + g to share 1 of the same pair.
template <int STEPS>
__device__ __forceinline__ void unpack_a_unit(const uint8_t* raw, uint8_t* planes, int half, int ltid) {
  const int warp = ltid >> 5, g = ltid & 7, share = (ltid >> 3) & 1, ka = (ltid >> 4) & 1;
  const uint8_t* q = raw + share * (A_RAW / 2) + ka * (A_RAW / 4) + (warp * 8 + g) * 128;
  uint8_t* d = planes + (warp * 16 + share * 8 + g) * KC + (((half * 2 + ka) ^ (g >> 1)) << 4);
  constexpr int NL = 8 / STEPS;                    // loads of 16 bytes per step, 2 columns each
  #pragma unroll
  for (int st = 0; st < STEPS; ++st) {
    const int c0 = STEPS == 1 ? 0 : (st ^ share) * NL;
    u32 w[NL][4];
    #pragma unroll
    for (int i = 0; i < NL; ++i) { const uint4 v = *reinterpret_cast<const uint4*>(q + (((c0 + i) ^ g) << 4)); w[i][0] = v.x; w[i][1] = v.y; w[i][2] = v.z; w[i][3] = v.w; }
    #pragma unroll
    for (int i = 0; i < NL; ++i) fence_words(w[i]);   // all loads first, then the bytes
    u32 l[8][NL / 2];
    #pragma unroll
    for (int c = 0; c < NL / 2; ++c)
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const u32 w0 = w[2 * c][h], w1 = w[2 * c][2 + h], w2 = w[2 * c + 1][h], w3 = w[2 * c + 1][2 + h];
        const u32 t0 = __byte_perm(w0, w1, 0x5140u), t1 = __byte_perm(w2, w3, 0x5140u), t2 = __byte_perm(w0, w1, 0x7362u), t3 = __byte_perm(w2, w3, 0x7362u);
        l[4 * h + 0][c] = __byte_perm(t0, t1, 0x5410u); l[4 * h + 1][c] = __byte_perm(t0, t1, 0x7632u);
        l[4 * h + 2][c] = __byte_perm(t2, t3, 0x5410u); l[4 * h + 3][c] = __byte_perm(t2, t3, 0x7632u);
      }
    #pragma unroll
    for (int b = 0; b < 8; ++b)
      if constexpr (STEPS == 1) *reinterpret_cast<uint4*>(d + b * A_PLANE) = make_uint4(l[b][0], l[b][1], l[b][2], l[b][3]);
      else *reinterpret_cast<uint2*>(d + b * A_PLANE + c0 * 2) = make_uint2(l[b][0], l[b][1]);
  }
}

// Outputs of one consumer: 32 share pairs x NT columns, truncated with one random word for each pair
template <class RNG, int NT, int STASH>
__device__ __forceinline__ void write_truncated(u32 (&lo)[NT / 2], u32 (&hi)[NT / 2], u32* stash, int64_t* out, const int64_t* bias, const int64_t* res,
                                       long long base_r0, long long base_r1, int n0, int t, int N, int log2_div, const int64_t* seed_dev, long long seed_off) {
  MaskBlock<RNG> mblk;
  const u64 seed_ts = seed_dev ? static_cast<u64>(seed_dev[seed_off]) : 123ULL;
  RNG st;   // one stream for the outputs of this thread in this tile
  mask_init(&st, mblk, seed_ts, static_cast<u64>(base_r0 + (n0 + (t << 1))), 0);
  #pragma unroll
  for (int c = 0; c < NT / 8; ++c) {
    const int col0 = n0 + (c << 3) + (t << 1);
    if constexpr (STASH > 0) if (c == NT / 8 - STASH) {
      #pragma unroll
      for (int q = 0; q < 4 * STASH; ++q) { lo[NT / 2 - 4 * STASH + q] = stash[2 * q * 256]; hi[NT / 2 - 4 * STASH + q] = stash[(2 * q + 1) * 256]; }
    }
    if (col0 < N) {
      const long long ea = base_r0 + col0;
      u64 q0a, q1a, q0b, q1b;
      ts::ts1_biased_st(&st, (static_cast<u64>(hi[c*4+0]) << 32) | lo[c*4+0], (static_cast<u64>(hi[c*4+2]) << 32) | lo[c*4+2], log2_div, &q0a, &q1a);
      ts::ts1_biased_st(&st, (static_cast<u64>(hi[c*4+1]) << 32) | lo[c*4+1], (static_cast<u64>(hi[c*4+3]) << 32) | lo[c*4+3], log2_div, &q0b, &q1b);
      if (bias) {
        const longlong2 bv = *reinterpret_cast<const longlong2*>(bias + col0);
        q0a += static_cast<u64>(bv.x); q0b += static_cast<u64>(bv.y);
      }
      if (res) {
        const ulonglong2 r0 = *reinterpret_cast<const ulonglong2*>(res + ea);
        const ulonglong2 r1 = *reinterpret_cast<const ulonglong2*>(res + base_r1 + col0);
        q0a += r0.x; q0b += r0.y; q1a += r1.x; q1b += r1.y;
      }
      *reinterpret_cast<ulonglong2*>(out + ea) = make_ulonglong2(q0a, q0b);
      *reinterpret_cast<ulonglong2*>(out + base_r1 + col0) = make_ulonglong2(q1a, q1b);
    }
  }
}
// The same without truncation
template <int NT>
__device__ __forceinline__ void write_sums(const u32 (&lo)[NT / 2], const u32 (&hi)[NT / 2], int64_t* out, const int64_t* bias, const int64_t* res,
                                        long long base_r0, long long base_r1, int n0, int t, int N) {
  #pragma unroll
  for (int c = 0; c < NT / 8; ++c) {
    const int col0 = n0 + (c << 3) + (t << 1);
    if (col0 < N) {
      u64 q1a = (static_cast<u64>(hi[c*4+2]) << 32) | lo[c*4+2], q1b = (static_cast<u64>(hi[c*4+3]) << 32) | lo[c*4+3];
      if (res) { const ulonglong2 r1 = *reinterpret_cast<const ulonglong2*>(res + base_r1 + col0); q1a += r1.x; q1b += r1.y; }
      *reinterpret_cast<ulonglong2*>(out + base_r1 + col0) = make_ulonglong2(q1a, q1b);
    }
  }
  #pragma unroll
  for (int c = 0; c < NT / 8; ++c) {
    const int col0 = n0 + (c << 3) + (t << 1);
    if (col0 < N) {
      u64 q0a = (static_cast<u64>(hi[c*4+0]) << 32) | lo[c*4+0], q0b = (static_cast<u64>(hi[c*4+1]) << 32) | lo[c*4+1];
      if (bias) { const longlong2 bv = *reinterpret_cast<const longlong2*>(bias + col0); q0a += static_cast<u64>(bv.x); q0b += static_cast<u64>(bv.y); }
      if (res) { const ulonglong2 r0 = *reinterpret_cast<const ulonglong2*>(res + base_r0 + col0); q0a += r0.x; q0b += r0.y; }
      *reinterpret_cast<ulonglong2*>(out + base_r0 + col0) = make_ulonglong2(q0a, q0b);
    }
  }
}

template <int LVLS, int NT>
struct Geo {
  static constexpr uint32_t B_PLANE = static_cast<uint32_t>(NT) * KC, B_WG = LVLS * B_PLANE;   // one limb, all limbs of one consumer
  static constexpr uint32_t STAGE = A_STAGE + 2 * B_WG;
  // NT = 160, 192: accumulators + random numbers of the epilogue exceed the registers. After the last MMA the words of the last STASH groups of 8 columns (8 words per thread) wait in shared memory.
  static constexpr int STASH = (NT == 192) ? 3 : (NT == 160) ? 1 : 0;
  static constexpr uint32_t STASH_B = STASH * 8u * 256u * 4u;
  static constexpr int STAGES = 3 * STAGE + STASH_B + 2u * A_RAW <= SM_MAX ? 3 : 2;
  static constexpr uint32_t SM_RAW = STAGES * STAGE;
  static constexpr int RAWS_MAX = static_cast<int>((SM_MAX - SM_RAW - STASH_B) / A_RAW), RAWS = RAWS_MAX > 4 ? 4 : RAWS_MAX;   // units of 64-bit words
  static constexpr uint32_t SM_STASH = SM_RAW + RAWS * A_RAW, SM_BAR = SM_STASH + STASH_B, SMEM = SM_BAR + 128;
  static_assert(SMEM <= SM_MAX + 128u && RAWS >= 1, "shared memory of one SM");
  // registers per thread, producer + 2 consumers = 3 x 168
  static constexpr int RCONS = NT >= 160 ? 224 : 208, RPROD = 504 - 2 * RCONS;
  static constexpr int UNPACK_STEPS = RPROD >= 80 ? 1 : 2;                                  // the producer splits 16 columns per thread at once or in two steps
};

// Position of a tile: the output is cut into stripes of swizzle_m tile rows
__device__ __forceinline__ void locate_tile(int tile_id, int grid_m, int grid_n, int swizzle_m, int& cta_m, int& nt) {
  if (swizzle_m <= 1) {
    nt = tile_id / grid_m;
    cta_m = tile_id - nt * grid_m;
  } else {
    const int stripe_size = swizzle_m * grid_n;
    const int stripe_id = tile_id / stripe_size;
    const int rem = tile_id - stripe_id * stripe_size;
    const int m_base = stripe_id * swizzle_m;
    const int m_in_stripe = (grid_m - m_base < swizzle_m) ? (grid_m - m_base) : swizzle_m;
    nt = rem / m_in_stripe;
    cta_m = m_base + (rem - nt * m_in_stripe);
  }
}

enum { TRUNCATE, SUMS, PARTIAL };  // outputs: truncated, 64-bit sums, sums of one part of K

template <int LVLS, int NT, bool RS, int END, class TmaA, class TmaB>
__global__ void LIMB_LAUNCH_BOUNDS(384, 1)
linear_limb_kernel(__grid_constant__ const TmaA tmaA, __grid_constant__ const TmaB tmaB, int64_t* __restrict__ out,
             const int64_t* __restrict__ bias, const int64_t* __restrict__ res, int M, int K, int N, int splits, int log2_div,
             const int64_t* __restrict__ seed_dev, long long seed_off, int grid_m, int grid_n, int swizzle_m, int kb_per) {
  using namespace cute;
  static_assert(LVLS == 2 || LVLS == 3, "LVLS"); static_assert(NT == 128 || NT == 160 || NT == 192, "NT");
  using G = Geo<LVLS, NT>;
  constexpr int NREGS = NT / 2, STAGES = G::STAGES, RAWS = G::RAWS;
  constexpr uint32_t B_PLANE = G::B_PLANE, B_WG = G::B_WG, STAGE = G::STAGE, SM_RAW = G::SM_RAW, SM_BAR = G::SM_BAR;

  extern __shared__ __align__(1024) uint8_t smem_dyn[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem_dyn + SM_BAR);     // stage s holds the limb planes of A and the weights
  uint64_t* empty = full + STAGES;                                     // both consumers are through with stage s
  uint64_t* raw_full = empty + STAGES;                                 // unit of 64-bit words is there
  uint64_t* raw_free = raw_full + RAWS;                                // all warps of the producer have split it

  const int tid = threadIdx.x, wg = tid >> 7;
  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) { wg_mbar_init(&full[s], 6u); wg_mbar_init(&empty[s], 8u); }
    #pragma unroll
    for (int s = 0; s < RAWS; ++s) { wg_mbar_init(&raw_full[s], 1u); wg_mbar_init(&raw_free[s], 4u); }
    wg_mbar_fence_init();
  }
  __syncthreads();

  const int tiles_mn = grid_m * grid_n, total_tiles = tiles_mn * splits, n_kb = K / KC;             // kb_per: stages per part of K
  const int tile_step = static_cast<int>(gridDim.x);
  auto first_tile = [] { int b = static_cast<int>(blockIdx.x); asm volatile("" : "+r"(b)); return b; };   // read by each role for itself, else the compiler keeps it in local memory

  if (wg == 0) {
    if constexpr (G::RCONS != G::RPROD) cutlass::arch::warpgroup_reg_dealloc<G::RPROD>();
    const void* dA = tmaA.get_tma_descriptor(); const void* dB = tmaB.get_tma_descriptor();
    struct Pos { int tile, kb0, kb1, m, n; };                          // a tile: range of K in stages, first share pair, first column
    auto locate = [&](Pos& q) {
      if (q.tile >= total_tiles) return;
      const int sp = q.tile / tiles_mn; locate_tile(q.tile - sp * tiles_mn, grid_m, grid_n, swizzle_m, q.m, q.n);
      q.m *= 32; q.n *= 2 * NT; q.kb0 = sp * kb_per; q.kb1 = std::min(q.kb0 + kb_per, n_kb);
    };
    const int pw = tid >> 5; const bool wl = (tid & 31) == 0;          // warp of the producer, its first thread starts copies
    if (tid == 0) { cute::prefetch_tma_descriptor(tmaA.get_tma_descriptor()); cute::prefetch_tma_descriptor(tmaB.get_tma_descriptor()); }
    int p = 0, w = 0; uint32_t e_phase = 1u;                           // stages filled so far, next one, phase of its barrier
    // every warp splits its 16 rows; the copies are spread over the four warps
    Pos f{first_tile()}; locate(f); int fu = 2 * f.kb0;              // next unit of 64-bit words to fetch: 32 columns, both shares of 32 rows
    auto fetch_raw = [&](int slot) {
      wg_mbar_expect_tx(&raw_full[slot], A_RAW);
      SM90_TMA_LOAD::copy(dA, &raw_full[slot], 0ull, smem_dyn + SM_RAW + slot * A_RAW, 0, f.m, fu * (KR / 16), 0);
    };
    auto next_raw = [&] { if (++fu == 2 * f.kb1) { f.tile += tile_step; locate(f); fu = 2 * f.kb0; } };
    for (int s = 0; s < RAWS; ++s) if (f.tile < total_tiles) { if (tid == 0) fetch_raw(s); next_raw(); }
    constexpr int LAG = RAWS >= 3 ? 1 : 0;                           // a unit is refilled LAG steps after it was split, so that the warp that does it need not wait for the others
    int v = 0, u = 0, lu = 0; uint32_t u_phase = 0u, l_phase = 0u;   // units split so far, next one, next one to refill
    for (Pos c{first_tile()}; c.tile < total_tiles; c.tile += tile_step) {
      locate(c);
      for (int kb = c.kb0; kb < c.kb1; ++kb) {
        if (p >= STAGES) wg_mbar_wait(&empty[w], e_phase);
        uint8_t* stage = smem_dyn + static_cast<uint32_t>(w) * STAGE;
        const int bw = pw - ((p & 1) ? 0 : 2);                       // weights of consumer bw: warps 2, 3 in even stages, 0, 1 in odd ones
        if (wl && bw >= 0 && bw < 2) {
          wg_mbar_expect_tx(&full[w], B_WG);
          SM90_TMA_LOAD::copy(dB, &full[w], 0ull, stage + A_STAGE + bw * B_WG, kb * KC, c.n + bw * NT, 0);
        }
        for (int half = 0; half < 2; ++half) {
          wg_mbar_wait(&raw_full[u], u_phase);
          unpack_a_unit<G::UNPACK_STEPS>(smem_dyn + SM_RAW + u * A_RAW, stage, half, tid);
          __syncwarp();
          if (wl) wg_mbar_arrive(&raw_free[u]);
          if (v >= LAG && f.tile < total_tiles) {
            if (wl && pw == (v & 3)) { wg_mbar_wait(&raw_free[lu], l_phase); fetch_raw(lu); }
            if (++lu == RAWS) { lu = 0; l_phase ^= 1u; }
            next_raw();
          }
          ++v; if (++u == RAWS) { u = 0; u_phase ^= 1u; }
        }
        if (wl) wg_mbar_arrive(&full[w]);
        ++p; if (++w == STAGES) { w = 0; e_phase ^= 1u; }
      }
    }
    return;
  }

  if constexpr (G::RCONS != G::RPROD) cutlass::arch::warpgroup_reg_alloc<G::RCONS>();
  const int cwg = wg - 1, ltid = tid & 127, warp = ltid >> 5, lane = ltid & 31, g = lane >> 2, t = lane & 3, Mhalf = M >> 1;
  const uint32_t sbase = cute::cast_smem_ptr_to_uint(smem_dyn);
  int r = 0; uint32_t f_phase = 0u;
  for (int tile_id = first_tile(); tile_id < total_tiles; tile_id += tile_step) {
    const int sp = tile_id / tiles_mn;
    int cta_m, nt; locate_tile(tile_id - sp * tiles_mn, grid_m, grid_n, swizzle_m, cta_m, nt);
    const int n0 = (nt * 2 + cwg) * NT, kb0 = sp * kb_per, kb1 = std::min(kb0 + kb_per, n_kb);
    const bool active = n0 < N;                    // the last tile may have no columns for the second consumer

    u32 acc_lo[NREGS], acc_hi[NREGS];
    #pragma unroll
    for (int i = 0; i < NREGS; ++i) acc_lo[i] = 0u;
    init_high_words(acc_hi);
    fence_regs(acc_lo);

    u32 ra[2][2][4];
    if constexpr (RS) {
      #pragma unroll
      for (int i = 0; i < 16; ++i) (&ra[0][0][0])[i] = 0u;
    }
    int prev = -1;
    for (int kb = kb0; kb < kb1; ++kb) {
      wg_mbar_wait(&full[r], f_phase);
      const uint32_t st = sbase + static_cast<uint32_t>(r) * STAGE;
      const uint64_t db = desc_sw64(st + A_STAGE + cwg * B_WG);
      if constexpr (!RS) {                         // A from shared memory
        const uint64_t da = desc_sw64(st);
        auto mma = [&](int i, int j) { mma64_ss<NT>(acc_lo, acc_hi, i + j, da + i * (A_PLANE >> 4), db + j * (B_PLANE >> 4)); };
        // the pairs of limb 0 are their own batch: once it is issued, the wait for the batches before it ends at the first MMA of this stage and the stage before is free early
        if (active) {
          wg_arrive();
          #pragma unroll
          for (int j = 0; j < LVLS; ++j) mma(0, j);
          wg_commit();
          wg_wait<1>();
        }
        if (prev >= 0 && lane == 0) wg_mbar_arrive(&empty[prev]);
        if (active) {
          wg_arrive();
          #pragma unroll
          for (int i = 1; i < 8; ++i) {
            #pragma unroll
            for (int j = 0; j < LVLS; ++j) if (i + j < 8) mma(i, j);
          }
          wg_commit();
        }
      } else {                                     // A in registers: one limb of 64 columns (8 words) works, the next one is read from its plane meanwhile
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (active) {
            wg_wait<1>();                          // the limb before the last one is through: its registers are free
            fence_words(ra[i & 1][0]); fence_words(ra[i & 1][1]);
          }
          if (i == 1 && prev >= 0 && lane == 0) wg_mbar_arrive(&empty[prev]);   // all pairs of the stage before are through
          if (active) {
            const uint8_t* pl = smem_dyn + static_cast<uint32_t>(r) * STAGE + i * A_PLANE + (warp * 16 + g) * KC + t * 4;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
              #pragma unroll
              for (int c = 0; c < 2; ++c) {
                const int off = ((h * 2 + c) ^ (g >> 1)) << 4;
                ra[i & 1][h][c * 2 + 0] = *reinterpret_cast<const u32*>(pl + off);
                ra[i & 1][h][c * 2 + 1] = *reinterpret_cast<const u32*>(pl + 8 * KC + off);
              }
            }
            fence_words(ra[i & 1][0]); fence_words(ra[i & 1][1]);
            wg_arrive();
            #pragma unroll
            for (int j = 0; j < LVLS; ++j)
              if (i + j < 8) mma64_rs<NT>(acc_lo, acc_hi, i + j, ra[i & 1][0], ra[i & 1][1], db + j * (B_PLANE >> 4), db + j * (B_PLANE >> 4) + 2u);
            wg_commit();
          }
        }
      }
      #pragma unroll
      for (int i = 0; i < NREGS; ++i) keep(acc_hi[i]);
      prev = r;
      if (++r == STAGES) { r = 0; f_phase ^= 1u; }
    }
    wg_wait<0>();
    if (prev >= 0 && lane == 0) wg_mbar_arrive(&empty[prev]);
    fence_regs(acc_lo);

    u32* stash = reinterpret_cast<u32*>(smem_dyn + G::SM_STASH) + cwg * 128 + ltid;
    if constexpr (G::STASH > 0 && END == TRUNCATE) {
      #pragma unroll
      for (int q = 0; q < 4 * G::STASH; ++q) { stash[2 * q * 256] = acc_lo[NREGS - 4 * G::STASH + q]; stash[(2 * q + 1) * 256] = acc_hi[NREGS - 4 * G::STASH + q]; }
      asm volatile("" ::: "memory");
    }
    const int m_r0 = cta_m * 32 + (warp << 3) + g;
    if (active && m_r0 < Mhalf) {
      const long long base_r0 = static_cast<long long>(m_r0) * N, base_r1 = static_cast<long long>(m_r0 + Mhalf) * N;
      if constexpr (END == TRUNCATE) write_truncated<PhiloxStream, NT, G::STASH>(acc_lo, acc_hi, stash, out, bias, res, base_r0, base_r1, n0, t, N, log2_div, seed_dev, seed_off);
      else if constexpr (END == PARTIAL) write_sums<NT>(acc_lo, acc_hi, out + static_cast<size_t>(sp) * M * N, nullptr, nullptr, base_r0, base_r1, n0, t, N);
      else write_sums<NT>(acc_lo, acc_hi, out, bias, res, base_r0, base_r1, n0, t, N);
    }
  }
}

// Sum of the parts of a split K, truncation, bias, residual
__global__ void __launch_bounds__(256)
sum_and_truncate_kernel(const int64_t* __restrict__ partial, int64_t* __restrict__ C, const int64_t* __restrict__ bias, const int64_t* __restrict__ res, int M, int N, int splits, int log2_div, const int64_t* __restrict__ seed_dev, long long seed_off) {
  MaskBlock<PhiloxStream> mblk;
  const u64 seed_ts = seed_dev ? static_cast<u64>(seed_dev[seed_off]) : 123ULL;
  const int Mhalf = M >> 1;
  const long long half_off = static_cast<long long>(Mhalf) * N;
  const size_t sp_stride = static_cast<size_t>(M) * N;
  const long long n_groups = static_cast<long long>(Mhalf) * (N >> 1);
  for (long long g = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
       g < n_groups; g += static_cast<long long>(gridDim.x) * blockDim.x) {
    __shared__ unsigned int s_mw[mask_fill_words<PhiloxStream, 1, 512>::value];
    mask_cta_fill<PhiloxStream, 1, 512>(s_mw, mblk, seed_ts, static_cast<u64>(g >> 8), 512);
    const long long e0 = g << 1;
    const int col0 = static_cast<int>(e0 % N);
    u64 a0 = 0, a1 = 0, b0 = 0, b1 = 0;
    for (int s = 0; s < splits; ++s) {
      const int64_t* p0 = partial + static_cast<size_t>(s) * sp_stride + e0;
      const int64_t* p1 = p0 + half_off;
      ulonglong2 u0 = *reinterpret_cast<const ulonglong2*>(p0);
      ulonglong2 u1 = *reinterpret_cast<const ulonglong2*>(p1);
      a0 += u0.x; a1 += u0.y; b0 += u1.x; b1 += u1.y;
    }
    u64 q0a, q1a, q0b, q1b;
    ts::ts1_biased(s_mw[2 * threadIdx.x], a0, b0, log2_div, &q0a, &q1a);
    ts::ts1_biased(s_mw[2 * threadIdx.x + 1], a1, b1, log2_div, &q0b, &q1b);
    if (bias) {
      const longlong2 bv = *reinterpret_cast<const longlong2*>(bias + col0);
      q0a += static_cast<u64>(bv.x);
      q0b += static_cast<u64>(bv.y);
    }
    if (res) {
      const ulonglong2 r0 = *reinterpret_cast<const ulonglong2*>(res + e0);
      const ulonglong2 r1 = *reinterpret_cast<const ulonglong2*>(res + half_off + e0);
      q0a += r0.x; q0b += r0.y;
      q1a += r1.x; q1b += r1.y;
    }
    *reinterpret_cast<ulonglong2*>(C + e0) = make_ulonglong2(q0a, q0b);
    *reinterpret_cast<ulonglong2*>(C + half_off + e0) = make_ulonglong2(q1a, q1b);
  }
}

__global__ void __launch_bounds__(256)
sum_kernel(const int64_t* __restrict__ partial, int64_t* __restrict__ C, const int64_t* __restrict__ bias, const int64_t* __restrict__ res, int M, int N, int splits) {
  const int Mhalf = M >> 1;
  const long long half_off = static_cast<long long>(Mhalf) * N;
  const size_t sp_stride = static_cast<size_t>(M) * N;
  const long long n_groups = static_cast<long long>(Mhalf) * (N >> 1);
  for (long long g = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
       g < n_groups; g += static_cast<long long>(gridDim.x) * blockDim.x) {
    const long long e0 = g << 1;
    const int col0 = static_cast<int>(e0 % N);
    u64 a0 = 0, a1 = 0, b0 = 0, b1 = 0;
    for (int s = 0; s < splits; ++s) {
      const int64_t* p0 = partial + static_cast<size_t>(s) * sp_stride + e0;
      const int64_t* p1 = p0 + half_off;
      ulonglong2 u0 = *reinterpret_cast<const ulonglong2*>(p0);
      ulonglong2 u1 = *reinterpret_cast<const ulonglong2*>(p1);
      a0 += u0.x; a1 += u0.y; b0 += u1.x; b1 += u1.y;
    }
    if (bias) {
      const longlong2 bv = *reinterpret_cast<const longlong2*>(bias + col0);
      a0 += static_cast<u64>(bv.x);
      a1 += static_cast<u64>(bv.y);
    }
    if (res) {
      const ulonglong2 r0 = *reinterpret_cast<const ulonglong2*>(res + e0);
      const ulonglong2 r1 = *reinterpret_cast<const ulonglong2*>(res + half_off + e0);
      a0 += r0.x; a1 += r0.y;
      b0 += r1.x; b1 += r1.y;
    }
    *reinterpret_cast<ulonglong2*>(C + e0) = make_ulonglong2(a0, a1);
    *reinterpret_cast<ulonglong2*>(C + half_off + e0) = make_ulonglong2(b0, b1);
  }
}

template <int LVLS, int NT, bool RS, int END>
void launch(const int64_t* A, const int8_t* B, int64_t* C, const int64_t* bias, const int64_t* res, int M, int K, int N, int parts, const int64_t* seeds, int swizzle_m, cudaStream_t stream) {
  constexpr int SMEM = Geo<LVLS, NT>::SMEM;
  auto* kernel = linear_limb_kernel<LVLS, NT, RS, END, TmaA_t, TmaB_t<NT, LVLS>>;
  static const cudaError_t set = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
  check(set);
  const int grid_m = ((M >> 1) + 31) / 32, grid_n = (N + 2 * NT - 1) / (2 * NT);
  int sms = 0;
  check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  kernel<<<std::min(grid_m * grid_n * parts, sms), 384, SMEM, stream>>>(make_tma_a(A, M >> 1, K), make_tma_b<NT, LVLS>(B, N, K), C, bias, res, M, K, N, parts, 16, seeds, 0, grid_m, grid_n, swizzle_m, (K / KC + parts - 1) / parts);
}

struct Data { const int64_t* A; const int8_t* B; int64_t *C, *partial; const int64_t *bias, *res, *seeds; };

template <int LVLS, int NT, bool RS>
void product(const Data& d, int M, int K, int N, int parts, int swizzle_m, bool truncate, cudaStream_t stream) {
  if (parts > 1) {
    launch<LVLS, NT, RS, PARTIAL>(d.A, d.B, d.partial, nullptr, nullptr, M, K, N, parts, d.seeds, swizzle_m, stream);
    const int blocks = static_cast<int>(std::min(4096LL, (static_cast<long long>(M >> 1) * (N >> 1) + 255) / 256));
    if (truncate) sum_and_truncate_kernel<<<blocks, 256, 0, stream>>>(d.partial, d.C, d.bias, d.res, M, N, parts, 16, d.seeds, 0);
    else sum_kernel<<<blocks, 256, 0, stream>>>(d.partial, d.C, d.bias, d.res, M, N, parts);
  } else if (truncate) launch<LVLS, NT, RS, TRUNCATE>(d.A, d.B, d.C, d.bias, d.res, M, K, N, 1, d.seeds, swizzle_m, stream);
  else launch<LVLS, NT, RS, SUMS>(d.A, d.B, d.C, d.bias, d.res, M, K, N, 1, d.seeds, swizzle_m, stream);
}

// Several launches as a CUDA graph, as the programs of the LLMs run them
struct Graph {
  cudaGraph_t graph; cudaGraphExec_t exec;
  template <class F> Graph(F&& launch, int times) {
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    launch(stream); launch(stream); check(cudaStreamSynchronize(stream));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < times; ++i) launch(stream);
    check(cudaStreamEndCapture(stream, &graph)); check(cudaGraphInstantiate(&exec, graph, 0)); check(cudaStreamDestroy(stream));
  }
  Graph(const Graph&) = delete;
  ~Graph() { cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); }
  void operator()() const { check(cudaGraphLaunch(exec, nullptr)); }
};

__global__ void fill_random(uint64_t* x, long long words, u64 mask) {
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < words; i += static_cast<long long>(gridDim.x) * blockDim.x) {
    u64 h = static_cast<u64>(i + 1) * 0x9e3779b97f4a7c15ULL;
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x[i] = (h ^ (h >> 31)) & mask;
  }
}
template <class T> void random(T* x, long long n, u64 mask = ~0ULL) { fill_random<<<512, 256>>>(reinterpret_cast<uint64_t*>(x), n * sizeof(T) / 8, mask); }

// Product of 64-bit words for every step-th row, to check the kernel with limb accumulation
__global__ void check_kernel(const int64_t* A, const int8_t* B, const int64_t* bias, const int64_t* res, const int64_t* C, int M, int K, int N, int lvls, int step, int* wrong) {
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < static_cast<long long>(M / step) * N; i += static_cast<long long>(gridDim.x) * blockDim.x) {
    const long long m = i / N * step + 13 % step, n = i % N;
    u64 sum = (m < M / 2 ? static_cast<u64>(bias[n]) : 0) + (res ? static_cast<u64>(res[m * N + n]) : 0);
    for (int k = 0; k < K; ++k) {
      long long w = 0;
      for (int j = 0; j < lvls; ++j) w += static_cast<long long>(B[(j * static_cast<long long>(N) + n) * K + k]) * (1LL << (8 * j));
      sum += static_cast<u64>(A[m * K + k]) * static_cast<u64>(w);
    }
    if (sum != static_cast<u64>(C[m * N + n])) atomicAdd(wrong, 1);
  }
}

// Tiles of 64 rows and 2 NT columns, RS: A in registers, K in parts, swizzle_m tile rows per stripe
template <int LVLS, int NT, bool RS>
void run(const char* model, int prompt, const char* layer, int K, int N, bool residual, int parts = 1, int swizzle_m = 4) {
  const int M = 2 * prompt;
  Buffer<int64_t> A(static_cast<size_t>(M) * K), bias(N), res(residual ? static_cast<size_t>(M) * N : 1), C(static_cast<size_t>(M) * N), partial(parts > 1 ? static_cast<size_t>(parts) * M * N : 1), seeds(64), correction(N);
  Buffer<int8_t> A_limbs(8ULL * M * K), B(static_cast<size_t>(LVLS) * N * K);
  random<int64_t>(A, static_cast<long long>(M) * K); random<int64_t>(bias, N, 0x7fffffff); random<int64_t>(seeds, 64); random<int64_t>(correction, N);
  if (residual) random<int64_t>(res, static_cast<long long>(M) * N, 0x7fffffff);
  random<int8_t>(A_limbs, 8LL * M * K); random<int8_t>(B, static_cast<long long>(LVLS) * N * K, 0x3f3f3f3f3f3f3f3fULL);
  const int64_t* r = residual ? static_cast<int64_t*>(res) : nullptr;
  const Data d{A, B, C, partial, bias, r, seeds};
#if EXACT
  product<LVLS, NT, RS>(d, M, K, N, parts, swizzle_m, false, nullptr);
  Buffer<int> count(1);
  int wrong = 0, step = std::max(M / 16, 1);
  check(cudaMemset(count, 0, sizeof(int)));
  check_kernel<<<2048, 256>>>(A, B, bias, r, C, M, K, N, LVLS, step, count);
  check(cudaMemcpy(&wrong, count, sizeof(int), cudaMemcpyDeviceToHost));
  printf("%s,%d,%s,%d: %d of %d outputs differ\n", model, prompt, layer, LVLS, wrong, M / step * N);
#else
  const int times = prompt >= 2048 ? 3 : 5, runs = prompt >= 2048 ? 7 : 11;
  const Graph software([&](cudaStream_t s) {
    if (!gemm_s8limb_wgmma_try(A_limbs, B, correction, C, bias, r, M, K, N, 8, LVLS, 16, M / 2, s, 0, reinterpret_cast<const long long*>(static_cast<int64_t*>(seeds)), 0)) check(cudaErrorInvalidValue);
  }, times);
  const Graph limbs([&](cudaStream_t s) { product<LVLS, NT, RS>(d, M, K, N, parts, swizzle_m, true, s); }, times);
  const Graph sums([&](cudaStream_t s) { product<LVLS, NT, RS>(d, M, K, N, parts, swizzle_m, false, s); }, times);
  auto us = median_us({std::cref(software), std::cref(limbs), std::cref(sums)}, 0, runs);
  for (double& t : us) t /= times;
  printf("%s,%d,%s,%d,%.2f,%.2f,%.2f,%.2f\n", model, prompt, layer, LVLS, us[0], us[1], us[2], std::max(0.0, us[1] - us[2]));
#endif
  fflush(stdout);
}
}  // namespace limb

int main() {
  using namespace limb;
  maskedml_knob_set("MASKEDML_MASK_RNG", "philox");
  maskedml_knob_set("MASKEDML_S8_WG_TMA", "1");
  if (!EXACT) puts("model,prompt,projection,limb_levels,software,latc,latc_gemm,masks");
  for (int S = 128; S <= 4096; S *= 2) {
    const char* m = "Llama-3-8B";
    if (S == 128) run<2, 192, false>(m, S, "qkv", 4096, 6144, false, 2); else if (S == 256) run<2, 192, false>(m, S, "qkv", 4096, 6144, false); else run<2, 128, true>(m, S, "qkv", 4096, 6144, false);
    if (S == 4096) run<2, 192, false>(m, S, "o", 4096, 4096, true); else run<2, 128, true>(m, S, "o", 4096, 4096, true, S == 128 ? 2 : 1);
    if (S == 4096) run<2, 192, false>(m, S, "gu", 4096, 28672, false, 1, 8); else if (S == 128 || S == 1024) run<2, 160, true>(m, S, "gu", 4096, 28672, false); else run<2, 128, true>(m, S, "gu", 4096, 28672, false);
    run<2, 128, true>(m, S, "dn", 14336, 4096, true, S == 128 ? 2 : 1);
    m = "Qwen3-14B";
    if (S == 512 || S == 4096) run<2, 160, true>(m, S, "qkv", 5120, 7168, false); else run<2, 128, true>(m, S, "qkv", 5120, 7168, false);
    if (S <= 1024) run<2, 160, true>(m, S, "o", 5120, 5120, true, S == 128 ? 2 : 1); else run<2, 128, true>(m, S, "o", 5120, 5120, true);
    if (S == 128) run<2, 192, false>(m, S, "gu", 5120, 34816, false); else if (S >= 2048) run<2, 160, true>(m, S, "gu", 5120, 34816, false, 1, 8); else run<2, 128, true>(m, S, "gu", 5120, 34816, false);
    if (S <= 512 || S == 4096) run<2, 160, true>(m, S, "dn", 17408, 5120, true, S == 128 ? 2 : 1); else run<2, 128, true>(m, S, "dn", 17408, 5120, true);
    if (S == 256) run<3, 160, true>(m, S, "gu", 5120, 34816, false); else run<3, 128, true>(m, S, "gu", 5120, 34816, false, S == 128 ? 2 : 1, S == 4096 ? 8 : 4);
  }
}
