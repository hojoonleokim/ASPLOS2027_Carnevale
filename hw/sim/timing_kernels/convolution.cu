// Convolutions of ResNet-20 in training (masked weights) and in inference (public weights): software kernel and kernel with 64-bit limb accumulation
#include "conv_tc_wgmma.cu"
#include "limb_accumulation.cuh"
#include <random>
#include <string>
#include <utility>

namespace limb {
using namespace nonllm_tc;

// f(0) ... f(N - 1) with constant arguments
#define ALWAYS_INLINE __attribute__((always_inline))
template <int... I, class F> __device__ __forceinline__ void unroll_seq(std::integer_sequence<int, I...>, F&& f) { (f(std::integral_constant<int, I>{}), ...); }
template <int N, class F> __device__ __forceinline__ void unroll(F&& f) { unroll_seq(std::make_integer_sequence<int, N>{}, f); }

// Keeps an address or index in its register
template <class T> __device__ __forceinline__ void pin(T& v) { if constexpr (sizeof(T) == 8) asm volatile("" : "+l"(v)); else asm volatile("" : "+r"(v)); }

__device__ __forceinline__ uint64_t desc_add(uint64_t desc, u32 bytes) { return (desc & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(static_cast<u32>(desc) + (bytes >> 4)); }

// Zeros for padded columns. The expression has a value per thread, because the compiler would put the same words of all threads into uniform registers.
__device__ __forceinline__ void zero_words(u32 (&z)[4]) {
  #pragma unroll
  for (int k = 0; k < 4; ++k) z[k] = static_cast<u32>(threadIdx.z) & static_cast<u32>(threadIdx.x * (k + 3));
}

// Barriers of the two warpgroups of a pair. A warpgroup says that it has reached a point and waits for the other one only where it must.
template <int PAIRS>
__device__ __forceinline__ void pair_barrier(int pair) {
  if constexpr (PAIRS == 1) __syncthreads();
  else asm volatile("bar.sync %0, 256;\n" :: "r"(pair + 1) : "memory");
}
__device__ __forceinline__ void reached(int point, int step, int share) { asm volatile("bar.arrive %0, 256;\n" :: "r"(1 + 4 * point + 2 * (step & 1) + share) : "memory"); }
__device__ __forceinline__ void wait_for_other(int point, int step, int share) { asm volatile("bar.sync %0, 256;\n" :: "r"(1 + 4 * point + 2 * (step & 1) + (share ^ 1)) : "memory"); }

// Order of the limbs of x: 0 7 1 6 2 5 3 4. Limb i has 8 - i products, so long and short batches of MMAs alternate.
template <int N> struct LimbOrder { static constexpr int i = (N & 1) ? 7 - N / 2 : N / 2; };
// Products in the batches FROM ... N - 1
template <int FROM, int N> struct Products { static constexpr int n = Products<FROM, N - 1>::n + 8 - LimbOrder<N - 1>::i; };
template <int N> struct Products<N, N> { static constexpr int n = 0; };

// Masked weights in shared memory. A step of 64 columns has two packed tiles of 32 columns, each with a plane per limb. RING < 0: all steps are there.
// Else there is place for two steps, and one place for the planes 8 - RING ... 7, which only the first RING limbs of x need.
template <int NT, int RING, int K_TILES>
struct Weights {
  static constexpr int PLANE = NT * 32, TILE = 8 * PLANE, STEPS = (K_TILES + 1) / 2;
  static constexpr bool ALL = (RING < 0) || (STEPS == 1);
  static constexpr int SP = ALL ? 0 : RING, MP = 8 - SP;
  static constexpr int STEP_BYTES = 2 * MP * PLANE;
  static constexpr int BYTES = ALL ? (K_TILES * TILE) : (2 * STEP_BYTES + 2 * SP * PLANE);
  __device__ __forceinline__ static uint64_t desc_step(uint64_t desc_b, int step) { return desc_add(desc_b, static_cast<u32>(ALL ? step * 2 * TILE : (step & 1) * STEP_BYTES)); }
  template <int H, int J>
  __device__ __forceinline__ static uint64_t desc(uint64_t desc_b, uint64_t desc_s) {
    if constexpr (ALL || J < MP) return desc_add(desc_s, (H * (ALL ? 8 : MP) + J) * PLANE);
    else return desc_add(desc_b, 2 * STEP_BYTES + (H * SP + J - MP) * PLANE);
  }
  template <int THREADS>
  __device__ __forceinline__ static void load_first(u8* sB, const u8* w, int tid) {
    if constexpr (ALL) {
      cp_async_tile<K_TILES * TILE, THREADS>(sB, w, tid);
    } else {
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        cp_async_tile<MP * PLANE, THREADS>(sB + h * MP * PLANE, w + h * TILE, tid);
        if constexpr (SP > 0) cp_async_tile<SP * PLANE, THREADS>(sB + 2 * STEP_BYTES + h * SP * PLANE, w + h * TILE + MP * PLANE, tid);
      }
    }
    cp_async_commit();
  }
  __device__ __forceinline__ static void wait_first() { cp_async_wait<0>(); __syncthreads(); }
  // A later step is loaded in rounds of 16 bytes per thread between the MMAs of the step before it
  template <int THREADS> static constexpr int ROUNDS = (2 * TILE) / (16 * THREADS);
  struct Next { const u8* src; u32 dst; };
  __device__ __forceinline__ static Next next(const u8* w, int step, int tid) {
    Next n{w + static_cast<size_t>(step * 2 * TILE + tid * 16), static_cast<u32>((step & 1) * STEP_BYTES + tid * 16)};
    pin(n.src); pin(n.dst);
    return n;
  }
  template <int THREADS, int R>
  __device__ __forceinline__ static void load_round(u8* sB, const Next& a, int step, int tid) {
    constexpr int PER = 16 * THREADS / PLANE, H = R * PER / 8, J0 = R * PER - 8 * H, J1 = J0 + PER;      // planes J0 ... J1 - 1 of half H
    static_assert(!ALL && PER >= 1 && 8 % PER == 0, "whole planes per round");
    constexpr int SRC = H * TILE + J0 * PLANE, DST = (H * MP + J0) * PLANE, DST_S = 2 * STEP_BYTES + (H * SP + J0 - MP) * PLANE;
    if (2 * step + H < K_TILES) {
      if constexpr (J1 <= MP) cp_async_16b_uncond(sB + a.dst + DST, a.src + SRC);
      else if constexpr (J0 >= MP) cp_async_16b_uncond(sB + DST_S + tid * 16, a.src + SRC);
      else cp_async_16b_uncond(sB + (tid < (MP - J0) * (PLANE / 16) ? a.dst + DST : static_cast<u32>(DST_S + tid * 16)), a.src + SRC);
    }
    if constexpr (R == ROUNDS<THREADS> - 1) cp_async_commit();
  }
};

// Output pixels of a pair of warpgroups: 8 x 8 pixels of image b (patch) or 64 consecutive pixels from m0
struct Pixels { int b, oh0, ow0, m0; bool patch; };
__device__ __forceinline__ bool output_pixel(const Pixels& p, const Conv2DDesc& d, const Tensor4DMutView& out, int row, int64_t* pix) {
  int b = p.b, oh = p.oh0 + (row >> 3), ow = p.ow0 + (row & 7);
  if (!p.patch) {
    const int HW = d.OH * d.OW, mg = p.m0 + row;
    if (mg >= d.n * HW) { *pix = 0; return false; }
    b = mg / HW;
    const int hw = mg - b * HW;
    oh = hw / d.OW; ow = hw - oh * d.OW;
  }
  *pix = static_cast<int64_t>(b) * out.sN + static_cast<int64_t>(oh) * out.sH + static_cast<int64_t>(ow) * out.sW;
  return oh < d.OH && ow < d.OW;
}
__device__ __forceinline__ u64 mask_pixel(const Pixels& p, const Conv2DDesc& d, int row) {
  if (p.patch) {
    const int oh = p.oh0 + (row >> 3), ow = p.ow0 + (row & 7);
    return (static_cast<u64>(p.b) * d.OH + (oh < d.OH ? oh : 0)) * d.OW + (ow < d.OW ? ow : 0);
  }
  const int mg = p.m0 + row;
  return static_cast<u64>(mg < d.n * d.OH * d.OW ? mg : 0);
}

// Masks s: each warpgroup of a pair draws half of them into s_m
template <class RNG, int CO_TILE>
__device__ __forceinline__ void draw_masks(u32* __restrict__ s_m, const MaskBlock<RNG>& mblk, u64 seed, const Pixels& p, const Conv2DDesc& d, int co0, int share, int t) {
  constexpr int HALF = CO_TILE / 2, N = HALF / 4;
  typedef typename std::conditional<mask_philox_stream<RNG>::value, maskedml_philox::PhiloxStreamG<2, true>, mask_group_t<RNG, 2>>::type S2;
  const auto block = mask_group_blk<S2, RNG>::get(mblk);
  const int stride = (d.CO + 1) & ~1;
  #pragma unroll 1
  for (int k = 0; k < N; ++k) {
    const int cv = share * N + k;
    int row, col;
    clayout_coord(t, cv << 1, row, col);
    const u64 e = mask_pixel(p, d, row) * static_cast<u64>(stride) + static_cast<u64>(co0 + col);
    S2 st;
    mask_init_aligned(&st, block, seed, e);
    #pragma unroll
    for (int v = 0; v < 2; ++v) {
      if (v == 1) mask_next_index(&st, block, seed, e + 1);
      const u64 s = random_u64(&st);
      const int r = (cv << 1) + v;
      s_m[(r << 7) + t] = static_cast<u32>(s);
      s_m[((HALF + r) << 7) + t] = static_cast<u32>(s >> 32);
    }
  }
}

// Accumulators at the start: 0, or s and -s in the warpgroup of share 0
template <bool MASKS, int N>
__device__ __forceinline__ void init_accumulators(u32 (&lo)[N], u32 (&hi)[N], const u32* __restrict__ s_m, int share, int t) {
  constexpr int HALF = N / 2;
  #pragma unroll
  for (int r = 0; r < N; ++r) lo[r] = 0u;
  init_high_words<true>(hi, static_cast<u32>(threadIdx.x) << 1);
  if constexpr (MASKS) {
    if (share == 0) {
      #pragma unroll
      for (int r = 0; r < HALF; ++r) {
        lo[r] = s_m[(r << 7) + t];
        hi[r] = s_m[((HALF + r) << 7) + t];
        const u64 minus_s = 0ULL - ((static_cast<u64>(hi[r]) << 32) | static_cast<u64>(lo[r]));
        lo[HALF + r] = static_cast<u32>(minus_s);
        hi[HALF + r] = static_cast<u32>(minus_s >> 32);
      }
    }
    #pragma unroll
    for (int r = 0; r < N; ++r) asm volatile("mov.b32 %0, %1;" : "=r"(lo[r]) : "r"(lo[r]));
  }
  fence_regs(lo);
}

// Late masks: warpgroup 1 draws its half before its MMAs, warpgroup 0 starts at once, draws the other half after its MMAs, and adds all
template <class RNG, int CO_TILE>
__device__ __forceinline__ void late_masks_1(u32* __restrict__ s_m, const MaskBlock<RNG>& mblk, u64 seed, const Pixels& p, const Conv2DDesc& d, int co0, int pair, int t) {
  draw_masks<RNG, CO_TILE>(s_m, mblk, seed, p, d, co0, 1, t);
  asm volatile("bar.arrive %0, 256;\n" :: "r"(9 + pair) : "memory");
}
template <class RNG, int CO_TILE>
__device__ __forceinline__ void late_masks_0(u32 (&lo)[CO_TILE], u32 (&hi)[CO_TILE], u32* __restrict__ s_m, const MaskBlock<RNG>& mblk, u64 seed, const Pixels& p, const Conv2DDesc& d, int co0, int pair, int t) {
  constexpr int HALF = CO_TILE / 2;
  draw_masks<RNG, CO_TILE>(s_m, mblk, seed, p, d, co0, 0, t);
  asm volatile("bar.sync %0, 256;\n" :: "r"(9 + pair) : "memory");
  #pragma unroll
  for (int r = 0; r < HALF; ++r) {
    const u64 s = (static_cast<u64>(s_m[((HALF + r) << 7) + t]) << 32) | static_cast<u64>(s_m[(r << 7) + t]);
    const u64 z0 = ((static_cast<u64>(hi[r]) << 32) | static_cast<u64>(lo[r])) + s, z1 = ((static_cast<u64>(hi[HALF + r]) << 32) | static_cast<u64>(lo[HALF + r])) - s;
    lo[r] = static_cast<u32>(z0); hi[r] = static_cast<u32>(z0 >> 32); lo[HALF + r] = static_cast<u32>(z1); hi[HALF + r] = static_cast<u32>(z1 >> 32);
  }
}

// Warpgroup 0 stores share 0 of the output, x0 w0 + s, and gives x0 w1 - s to warpgroup 1 in s_m. Warpgroup 1 adds its two products to it and stores share 1.
template <int PAIRS, int N>
__device__ __forceinline__ void store_output(const u32 (&lo)[N], const u32 (&hi)[N], u32* __restrict__ s_m, const Pixels& p, const Conv2DDesc& d, const Tensor4DMutView& out, int co0, int share, int pair, int t) {
  constexpr int HALF = N / 2;
  const bool vec_out = out_is_vec128_nhwc(out);
  int t_out = t;
  asm volatile("" : "+r"(t_out));
  if (share == 0) {
    #pragma unroll
    for (int r = 0; r < HALF; ++r) { s_m[(r << 7) + t] = lo[HALF + r]; s_m[((HALF + r) << 7) + t] = hi[HALF + r]; }
  }
  pair_barrier<PAIRS>(pair);
  int64_t pix[2]; bool ok[2];
  #pragma unroll
  for (int v = 0; v < 2; ++v) {
    int row, col; clayout_coord(t_out, v << 1, row, col); (void)col;
    ok[v] = output_pixel(p, d, out, row, &pix[v]);
  }
  const int64_t share1 = static_cast<int64_t>(d.n) * out.sN;
  auto sum = [&](int r) {
    const u64 a = (static_cast<u64>(s_m[((HALF + r) << 7) + t]) << 32) | static_cast<u64>(s_m[(r << 7) + t]);
    const u64 b = (static_cast<u64>(hi[r]) << 32) | static_cast<u64>(lo[r]);
    const u64 c = (static_cast<u64>(hi[HALF + r]) << 32) | static_cast<u64>(lo[HALF + r]);
    return opaque_add_u64(pin_bar_u64(opaque_add_u64(a, b)), c);
  };
  #pragma unroll
  for (int cv = 0; cv < HALF / 2; ++cv) {
    const int r0 = cv << 1, r1 = r0 + 1;
    int row, col;
    clayout_coord(t_out, r0, row, col);
    u64 z0, z1;
    if (share == 0) {
      z0 = (static_cast<u64>(hi[r0]) << 32) | static_cast<u64>(lo[r0]);
      z1 = (static_cast<u64>(hi[r1]) << 32) | static_cast<u64>(lo[r1]);
    } else {
      z0 = sum(r0); z1 = sum(r1);
    }
    store_pair_co(out, pix[cv & 1] + (share ? share1 : 0), co0 + col, d.CO, z0, z1, ok[cv & 1], vec_out);
  }
}

// Patch of PATCH_H x 10 pixels of x in shared memory, split into limbs. The software only has patches of 10 x 10 pixels.
template <int CI, int PATCH_H, int THREADS>
__device__ __forceinline__ void load_patch(u32* __restrict__ sX, Tensor4DView x, int b, int oh0, int ow0, int H, int W, int tid) {
  if constexpr (PATCH_H == 10) return stage_patch_to_sX8<CI, THREADS>(sX, x, b, oh0, ow0, H, W, tid);
  else {
    static_assert(CI == 16, "16 channels");
    constexpr int PIX = PATCH_H * 10;
    const int64_t image = static_cast<int64_t>(b) * x.sN;
    const bool nhwc = (x.sC == 1);
    const bool vec128 = in_is_vec128_nhwc(x);
    for (int idx = tid; idx < PIX * 4; idx += THREADS) {
      int p, w4;
      if (nhwc) { p = idx / 4; w4 = idx - p * 4; }
      else { w4 = idx / PIX; p = idx - w4 * PIX; }
      const int py = p / 10, px = p - py * 10, ih = oh0 - 1 + py, iw = ow0 - 1 + px;
      u64 v0 = 0ULL, v1 = 0ULL, v2 = 0ULL, v3 = 0ULL;
      if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
        const int64_t base = image + static_cast<int64_t>(ih) * x.sH + static_cast<int64_t>(iw) * x.sW + static_cast<int64_t>(w4 << 2) * x.sC;
        if (vec128) {
          const ulonglong2 q0 = *reinterpret_cast<const ulonglong2*>(x.ptr + base);
          const ulonglong2 q1 = *reinterpret_cast<const ulonglong2*>(x.ptr + base + 2);
          v0 = q0.x; v1 = q0.y; v2 = q1.x; v3 = q1.y;
        } else {
          v0 = static_cast<u64>(x.ptr[base]);
          v1 = static_cast<u64>(x.ptr[base + x.sC]);
          v2 = static_cast<u64>(x.ptr[base + 2 * x.sC]);
          v3 = static_cast<u64>(x.ptr[base + 3 * x.sC]);
        }
      }
      u32 l[8];
      unpack_4u64_to_8u32(v0, v1, v2, v3, l);
      #pragma unroll
      for (int i = 0; i < 8; ++i) sX[(i * PIX + p) * 4 + w4] = l[i];
    }
  }
}

// Words of x that a thread takes from the patch: two rows, 8 columns of each half of a step. The addresses are computed once per step.
template <int CI, int PATCH_H>
struct PatchWords {
  static constexpr int PIX = PATCH_H * 10;
  static constexpr int TAPS = 64 / CI, WORDS = (CI == 16) ? 1 : 4;
  static constexpr u64 OFF = 0ULL | 1ULL << 5 | 2ULL << 10 | 10ULL << 15 | 11ULL << 20 | 12ULL << 25 | 20ULL << 30 | 21ULL << 35 | 22ULL << 40;  // pixel of each tap of the filter
  u32 q, t, p[TAPS][WORDS];
  __device__ __forceinline__ void init(int tid, int row) {
    q = static_cast<u32>((row + ((tid >> 5) << 1)) * 10 + ((tid & 31) >> 2));
    t = static_cast<u32>(tid & 3);
    if constexpr (CI == 16) { q = ((q << 2) + t) << 2; pin(q); }
    else { pin(q); pin(t); }
  }
  __device__ __forceinline__ void step(int step) {
    const u64 off = OFF >> (5 * TAPS * step);
    unroll<TAPS>([&](auto hc) ALWAYS_INLINE {
      constexpr int h = decltype(hc)::value;
      const u32 c = static_cast<u32>(off >> (5 * h)) & 31u;
      if constexpr (CI == 16) { p[h][0] = q + (c << 4); pin(p[h][0]); }
      else unroll<2>([&](auto rc) ALWAYS_INLINE {
        constexpr int r = decltype(rc)::value;
        const u32 pix = q + c + 10 * r, a = ((pix << 3) + (t ^ (pix & 4u))) << 2;
        p[h][r] = a; pin(p[h][r]);
        p[h][2 + r] = a ^ 16u; pin(p[h][2 + r]);
      });
    });
  }
  template <int OFFSET> __device__ __forceinline__ static u32 word(const u8* sX, u32 a) { return *reinterpret_cast<const u32*>(sX + a + 4 * OFFSET); }
  template <int LIMB>
  __device__ __forceinline__ void load(u32 (&a)[2][4], const u8* sX, int step) const {
    unroll<2>([&](auto hc) ALWAYS_INLINE {
      constexpr int h = decltype(hc)::value;
      unroll<4>([&](auto wc) ALWAYS_INLINE {
        constexpr int w = decltype(wc)::value;
        a[h][w] = 0u;
        if constexpr (CI == 16) { constexpr int tap = 2 * h + (w >> 1); if (4 * step + tap < 9) a[h][w] = word<LIMB * PIX * 4 + (w & 1) * 40>(sX, p[tap][0]); }
        else if constexpr (CI == 32) { if (2 * step + h < 9) a[h][w] = word<LIMB * PIX * 8>(sX, p[h][w]); }
        else a[h][w] = word<(h * 8 + LIMB) * PIX * 8>(sX, p[0][w]);
      });
    });
  }
};

// 3 x 3 convolutions with stride 1 and masked weights. Pair p of warpgroups computes the rows 8 p ... 8 p + 7 of a patch of 8 PAIRS x 8 pixels: one warpgroup
// multiplies share 0 of x with both shares of the weights, the other one share 1. X_LIMBS: limbs of x that are in registers at a time.
template <int CO_TILE, int CI, int PAIRS, int RING>
struct Memory3x3 {
  static constexpr int K_TILES = (CI * 9 + 31) / 32;
  using B = Weights<2 * CO_TILE, RING, K_TILES>;
  static constexpr int PATCH_H = 8 * PAIRS + 2;
  static constexpr int X_BYTES = (CI == 3) ? (16384 + 2560) : PATCH_H * 80 * CI;
  static constexpr int M_BYTES = 512 * CO_TILE;
  static constexpr bool M_OWN = B::ALL || PAIRS > 1;      // else the masks lie in the second step of the weights and later in share 0 of x
  static constexpr int BYTES = B::BYTES + 2 * X_BYTES + (M_OWN ? PAIRS * M_BYTES : 0);
};

template <class RNG, int CO_TILE, int CI, int PAIRS, int RING, int BLOCKS, int X_LIMBS, bool LATE_MASKS>
__global__ void LIMB_LAUNCH_BOUNDS(PAIRS * 256, BLOCKS)
conv3x3_limb_kernel(Tensor4DView x, const u8* __restrict__ w_packed, Tensor4DMutView out, Conv2DDesc d, u64 seed_s, const int64_t* __restrict__ sd, int64_t sbase) {
  using S = Memory3x3<CO_TILE, CI, PAIRS, RING>;
  using B = typename S::B;
  constexpr int THREADS = PAIRS * 256, NT = 2 * CO_TILE, K_TILES = S::K_TILES, STEPS = B::STEPS, HALVES = (K_TILES == 1) ? 1 : 2;
  constexpr int FREE_AT = (B::SP > 0 ? 2 * (B::SP - 1) : 0) + X_LIMBS;      // batch at which the planes with one place are free
  constexpr int LOAD_AT = FREE_AT + 1;                                       // batch of the first loads of the next step
  static_assert(B::ALL || PAIRS == 1, "barriers of one pair");
  static_assert(B::ALL || Products<(B::ALL ? 0 : LOAD_AT), 8>::n >= (B::ALL ? 0 : B::template ROUNDS<THREADS>), "a step has too few MMAs for the loads of the next one");
  constexpr bool MASKS = !mask_is_nodraw<RNG>::value, LATE = MASKS && LATE_MASKS;

  MaskBlock<RNG> mblk;
  u64 seed = seed_s;
  if constexpr (MASKS) { if (sd) seed = static_cast<u64>(sd[sbase + 1]); }
  extern __shared__ u8 smem[];
  u8* base = align256_smem(smem);
  const int tid = threadIdx.x, wg = tid >> 7, t = tid & 127, share = wg & 1, pair = wg >> 1;
  const int tw = (d.OW + 7) >> 3, th = (d.OH + 8 * PAIRS - 1) / (8 * PAIRS), pt = blockIdx.y % (tw * th), b = blockIdx.y / (tw * th);
  const int oh0 = (pt / tw) * 8 * PAIRS, ow0 = (pt % tw) << 3, co0 = static_cast<int>(blockIdx.x) * CO_TILE;
  const Pixels p{b, oh0 + 8 * pair, ow0, 0, true};

  u8* sB = base;
  u8* sX = base + B::BYTES + share * S::X_BYTES;
  u32* s_m = reinterpret_cast<u32*>(S::M_OWN ? base + B::BYTES + 2 * S::X_BYTES + pair * S::M_BYTES : base + B::STEP_BYTES);
  u32* s_z = S::M_OWN ? s_m : reinterpret_cast<u32*>(base + B::BYTES);
  const u8* w = w_packed + static_cast<size_t>(blockIdx.x) * K_TILES * B::TILE;
  const uint64_t desc_b = make_desc_sw32(sB);

  B::template load_first<THREADS>(sB, w, tid);
  if constexpr (CI == 3) stage_patch10x10_ci3_to_sA(sX, reinterpret_cast<u64*>(sX + 16384), x, b + share * d.n, oh0, ow0, d.H, d.W, t);
  else load_patch<CI, S::PATCH_H, PAIRS * 128>(reinterpret_cast<u32*>(sX), x, b + share * d.n, oh0, ow0, d.H, d.W, pair * 128 + t);
  if constexpr (MASKS && !LATE) draw_masks<RNG, CO_TILE>(s_m, mblk, seed, p, d, co0, share, t);
  B::wait_first();

  u32 lo[CO_TILE], hi[CO_TILE], a[X_LIMBS][HALVES][4], zero[4];
  if constexpr (LATE) { if (share == 1) late_masks_1<RNG, CO_TILE>(s_m, mblk, seed, p, d, co0, pair, t); }
  init_accumulators<MASKS && !LATE>(lo, hi, s_m, share, t);
  zero_words(zero);
  PatchWords<CI == 3 ? 16 : CI, S::PATCH_H> words;
  if constexpr (CI != 3) words.init(t, 8 * pair);
  #pragma unroll 1
  for (int step = 0; step < STEPS; ++step) {
    if (step > 0) { if constexpr (!B::ALL) wait_for_other(1, step, share); }
    if constexpr (CI != 3) words.step(step);
    const uint64_t desc_s = B::desc_step(desc_b, step);
    typename B::Next next;
    if constexpr (!B::ALL) next = B::next(w, step + 1, tid);
    unroll<8>([&](auto nc) ALWAYS_INLINE {
      constexpr int n = decltype(nc)::value, i = LimbOrder<n>::i, q = n % X_LIMBS;
      wg_wait<X_LIMBS - 1>();
      if constexpr (!B::ALL && n == FREE_AT) { if (step + 1 < STEPS) reached(0, step, share); }
      if constexpr (!B::ALL && n == LOAD_AT) { if (step + 1 < STEPS) wait_for_other(0, step, share); }
      if constexpr (!B::ALL && n == 7) { if (step + 1 < STEPS) { cp_async_wait<0>(); reached(1, step + 1, share); } }
      if constexpr (CI == 3) {
        load_rA_sw32_ldsm(a[q][0], sX + i * 2048, t);
      } else {
        words.template load<i>(a[q], sX, step);
      }
      fence_rA(a[q][0]);
      if constexpr (HALVES == 2) fence_rA(a[q][1]);
      wg_arrive();
      unroll<8 - i>([&](auto jc) ALWAYS_INLINE {
        constexpr int j = decltype(jc)::value;
        mma64_rs<NT, false>(lo, hi, i + j, a[q][0], (HALVES == 2) ? a[q][HALVES - 1] : zero, B::template desc<0, j>(desc_b, desc_s), B::template desc<1, j>(desc_b, desc_s));
        if constexpr (!B::ALL && n >= LOAD_AT) {
          constexpr int R = Products<LOAD_AT, n>::n + j;
          if constexpr (R < B::template ROUNDS<THREADS>) { if (step + 1 < STEPS) B::template load_round<THREADS, R>(sB, next, step + 1, tid); }
        }
      });
      wg_commit();
    });
    #pragma unroll
    for (int r = 0; r < CO_TILE; ++r) keep(hi[r]);
  }
  wg_wait<0>();
  fence_regs(lo);
  if constexpr (LATE) { if (share == 0) late_masks_0<RNG, CO_TILE>(lo, hi, s_m, mblk, seed, p, d, co0, pair, t); }
  store_output<PAIRS>(lo, hi, s_z, p, d, out, co0, share, pair, t);
}

// Rows of x for the other convolutions, straight from global memory
struct ImageRow { const int64_t* base; int32_t hw; };      // hw: first input pixel, two 16-bit numbers, -32000 behind the last output
__device__ __forceinline__ ImageRow image_row(int mg, int M, int HW, const Conv2DDesc& d, const int64_t* x, int64_t sN, int64_t share_off) {
  ImageRow r;
  if (mg < M) {
    const int b = mg / HW, hw = mg - b * HW, oh = hw / d.OW, ow = hw - oh * d.OW;
    const int ih = oh * d.sh - d.ph, iw = ow * d.sw - d.pw;
    r.base = x + static_cast<int64_t>(b) * sN + share_off;
    r.hw = static_cast<int32_t>(static_cast<u32>(static_cast<uint16_t>(static_cast<int16_t>(ih))) | (static_cast<u32>(static_cast<uint16_t>(static_cast<int16_t>(iw))) << 16));
  } else {
    r.base = x;
    r.hw = static_cast<int32_t>(static_cast<u32>(static_cast<uint16_t>(static_cast<int16_t>(-32000))) | (static_cast<u32>(static_cast<uint16_t>(static_cast<int16_t>(-32000))) << 16));
  }
  return r;
}
__device__ __forceinline__ void load_4_channels(u64 (&v)[4], int64_t sC, int64_t sH, int64_t sW, const Conv2DDesc& d, const ImageRow& r, int k, int K, int fh, int fw, int64_t ci_off, bool vec128) {
  v[0] = 0ULL; v[1] = 0ULL; v[2] = 0ULL; v[3] = 0ULL;
  if (k >= K) return;
  const int ih0 = static_cast<int>(static_cast<int16_t>(r.hw & 0xFFFF));
  const int iw0 = static_cast<int>(r.hw >> 16);
  const int ih = ih0 + fh;
  const int iw = iw0 + fw;
  if (ih >= 0 && ih < d.H && iw >= 0 && iw < d.W) {
    const int64_t* p = r.base + static_cast<int64_t>(ih) * sH + static_cast<int64_t>(iw) * sW + ci_off;
    if (vec128) {
      const ulonglong2 q0 = *reinterpret_cast<const ulonglong2*>(p);
      const ulonglong2 q1 = *reinterpret_cast<const ulonglong2*>(p + 2);
      v[0] = q0.x; v[1] = q0.y; v[2] = q1.x; v[3] = q1.y;
    } else {
      v[0] = static_cast<u64>(p[0]);
      v[1] = static_cast<u64>(p[sC]);
      v[2] = static_cast<u64>(p[2 * sC]);
      v[3] = static_cast<u64>(p[3 * sC]);
    }
  }
}
// 32 columns of the two rows of a thread
__device__ __forceinline__ void load_columns(u64 (&v)[4][4], const Tensor4DView& x, const Conv2DDesc& d, const ImageRow& r0, const ImageRow& r1, int kt, int t4, bool vec128) {
  const int K = d.CI * d.FH * d.FW;
  #pragma unroll
  for (int g = 0; g < 2; ++g) {
    const int k = (kt << 5) + (t4 << 2) + 16 * g, tap = k / d.CI, fh = tap / d.FW;
    const int64_t off = static_cast<int64_t>(k - tap * d.CI) * x.sC;
    load_4_channels(v[2 * g], x.sC, x.sH, x.sW, d, r0, k, K, fh, tap - fh * d.FW, off, vec128);
    load_4_channels(v[2 * g + 1], x.sC, x.sH, x.sW, d, r1, k, K, fh, tap - fh * d.FW, off, vec128);
  }
}
__device__ __forceinline__ void split_limbs(u32 (&a)[8][2][4], int h, const u64 (&v)[4][4]) {
  #pragma unroll
  for (int w = 0; w < 4; ++w) {
    transpose_4x4_bytes((u32)v[w][0], (u32)v[w][1], (u32)v[w][2], (u32)v[w][3], a[0][h][w], a[1][h][w], a[2][h][w], a[3][h][w]);
    transpose_4x4_bytes((u32)(v[w][0] >> 32), (u32)(v[w][1] >> 32), (u32)(v[w][2] >> 32), (u32)(v[w][3] >> 32), a[4][h][w], a[5][h][w], a[6][h][w], a[7][h][w]);
  }
}
template <int HALVES>
__device__ __forceinline__ void fence_limbs(u32 (&a)[8][2][4]) {
  #pragma unroll
  for (int i = 0; i < 8; ++i) { fence_rA(a[i][0]); if constexpr (HALVES == 2) fence_rA(a[i][1]); }
}

// The other convolutions with masked weights: two warpgroups, one for each share of x, for 64 consecutive output pixels. The 64 columns of x of a step are
// loaded DURING the MMAs of the step before, or before their own step (BOTH: at once, HALF: one half after the other).
enum { BOTH, DURING, HALF };
template <class RNG, int CO_TILE, int K_TILES, int RING, int BLOCKS, int X_LOADS, bool LATE_MASKS>
__global__ void LIMB_LAUNCH_BOUNDS(256, BLOCKS)
conv_limb_kernel(Tensor4DView x, const u8* __restrict__ w_packed, Tensor4DMutView out, Conv2DDesc d, u64 seed_s, const int64_t* __restrict__ sd, int64_t sbase) {
  using B = Weights<2 * CO_TILE, RING, K_TILES>;
  constexpr int THREADS = 256, NT = 2 * CO_TILE, STEPS = B::STEPS, HALVES = (K_TILES == 1) ? 1 : 2;
  constexpr bool MASKS = !mask_is_nodraw<RNG>::value, LATE = MASKS && LATE_MASKS;

  MaskBlock<RNG> mblk;
  u64 seed = seed_s;
  if constexpr (MASKS) { if (sd) seed = static_cast<u64>(sd[sbase + 1]); }
  extern __shared__ u8 smem[];
  u8* base = align256_smem(smem);
  const int tid = threadIdx.x, share = tid >> 7, t = tid & 127, warp = t >> 5, g = (t & 31) >> 2, t4 = tid & 3;
  const int HW = d.OH * d.OW, M = d.n * HW, m0 = static_cast<int>(blockIdx.y) << 6, co0 = static_cast<int>(blockIdx.x) * CO_TILE;
  const Pixels p{0, 0, 0, m0, false};

  u8* sB = base;
  u32* s_m = reinterpret_cast<u32*>(base + B::BYTES);
  const u8* w = w_packed + static_cast<size_t>(blockIdx.x) * K_TILES * B::TILE;
  const uint64_t desc_b = make_desc_sw32(sB);
  B::template load_first<THREADS>(sB, w, tid);

  const bool vec128 = in_is_vec128_nhwc(x);
  const int64_t share_off = share ? static_cast<int64_t>(d.n) * x.sN : 0LL;
  const ImageRow r0 = image_row(m0 + (warp << 4) + g, M, HW, d, x.ptr, x.sN, share_off);
  const ImageRow r1 = image_row(m0 + (warp << 4) + g + 8, M, HW, d, x.ptr, x.sN, share_off);
  u64 v[HALVES][4][4];
  auto load_x = [&](int step, int h) {
    if (2 * step + h < K_TILES) load_columns(v[h], x, d, r0, r1, 2 * step + h, t4, vec128);
    else {
      #pragma unroll
      for (int w = 0; w < 16; ++w) v[h][w >> 2][w & 3] = 0ULL;
    }
  };
  auto load_step = [&](int step) {
    #pragma unroll
    for (int h = 0; h < HALVES; ++h) load_x(step, h);
  };
  // With all weights in shared memory a padded step comes first: it has few loads of x, and those of the complete steps run during MMAs
  auto nth = [](int n) { return (B::ALL && (K_TILES & 1)) ? STEPS - 1 - n : n; };
  if constexpr (X_LOADS != HALF) load_step(nth(0));
  if constexpr (MASKS && !LATE) draw_masks<RNG, CO_TILE>(s_m, mblk, seed, p, d, co0, share, t);
  B::wait_first();

  u32 lo[CO_TILE], hi[CO_TILE], a[8][2][4], zero[4];
  if constexpr (LATE) { if (share == 1) late_masks_1<RNG, CO_TILE>(s_m, mblk, seed, p, d, co0, 0, t); }
  init_accumulators<MASKS && !LATE>(lo, hi, s_m, share, t);
  zero_words(zero);
  #pragma unroll 1
  for (int step = 0; step < STEPS; ++step) {
    if (X_LOADS == BOTH && step > 0) load_step(nth(step));
    #pragma unroll
    for (int h = 0; h < HALVES; ++h) {
      if constexpr (X_LOADS == HALF) load_x(nth(step), h);
      split_limbs(a, h, v[h]);
      if constexpr (X_LOADS == HALF) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) fence_rA(a[i][h]);
      }
    }
    fence_limbs<HALVES>(a);
    const uint64_t desc_s = B::desc_step(desc_b, nth(step));
    typename B::Next next;
    if constexpr (!B::ALL) next = B::next(w, step + 1, tid);
    if constexpr (!B::ALL) { if (step > 0) B::wait_first(); }
    wg_arrive();
    unroll<8>([&](auto ic) ALWAYS_INLINE {
      constexpr int i = decltype(ic)::value;
      unroll<8 - i>([&](auto jc) ALWAYS_INLINE {
        constexpr int j = decltype(jc)::value, R = 8 * i - i * (i - 1) / 2 + j;
        mma64_rs<NT, false>(lo, hi, i + j, a[i][0], (HALVES == 2) ? a[i][1] : zero, B::template desc<0, j>(desc_b, desc_s), B::template desc<1, j>(desc_b, desc_s));
        if constexpr (!B::ALL && R < B::template ROUNDS<THREADS>) { if (step + 1 < STEPS) B::template load_round<THREADS, R>(sB, next, step + 1, tid); }
        if constexpr (X_LOADS == DURING && R == 3) { if (step + 1 < STEPS) load_step(nth(step + 1)); }
      });
    });
    wg_commit();
    #pragma unroll
    for (int r = 0; r < CO_TILE; ++r) keep(hi[r]);
    wg_wait<0>();
    fence_regs(lo);
    fence_limbs<HALVES>(a);
  }
  if constexpr (LATE) { if (share == 0) late_masks_0<RNG, CO_TILE>(lo, hi, s_m, mblk, seed, p, d, co0, 0, t); }
  store_output<1>(lo, hi, s_m, p, d, out, co0, share, 0, t);
}

// 3 x 3 convolutions with stride 1 and public weights of LEVELS limbs: 8 x 8 pixels and 16 channels per block. Warpgroup g takes the steps g, g + WARPGROUPS, ...
// of 64 columns, warpgroup 0 adds the parts.
template <int CI, int LEVELS, int WARPGROUPS>
struct MemoryPublic {
  static constexpr int K_TILES = (CI * 9 + 31) / 32, STEPS = (K_TILES + 1) / 2;
  static constexpr int PLANE = 16 * 32, TILE = LEVELS * PLANE;
  static constexpr int B_BYTES = (K_TILES * TILE + 255) & ~255;
  static constexpr int X_BYTES = (CI == 3) ? (16384 + 2560) : CI * 800;
  static constexpr int PARTS = (WARPGROUPS < STEPS) ? WARPGROUPS : STEPS;
  static constexpr int BYTES = B_BYTES + X_BYTES + (PARTS - 1) * 16 * 512;
};

template <int CI, int LEVELS, int WARPGROUPS, int X_LIMBS>
__global__ void __launch_bounds__(WARPGROUPS * 128)
conv3x3_public_limb_kernel(Tensor4DView x, const s8* __restrict__ w_packed, Tensor4DMutView out, Conv2DDesc d, const int64_t* __restrict__ bias) {
  using S = MemoryPublic<CI, LEVELS, WARPGROUPS>;
  constexpr int THREADS = WARPGROUPS * 128, K_TILES = S::K_TILES, STEPS = S::STEPS, PLANE = S::PLANE, TILE = S::TILE, HALVES = (K_TILES == 1) ? 1 : 2;
  extern __shared__ u8 smem[];
  u8* base = align256_smem(smem);
  u8* sX = base + S::B_BYTES;
  const int tid = threadIdx.x, wg = tid >> 7, t = tid & 127, b = blockIdx.z, tw = (d.OW + 7) >> 3;
  const int oh0 = (static_cast<int>(blockIdx.y) / tw) << 3, ow0 = (static_cast<int>(blockIdx.y) % tw) << 3, co0 = static_cast<int>(blockIdx.x) * 16;
  const s8* w = w_packed + static_cast<size_t>(blockIdx.x) * K_TILES * TILE;

  cp_async_tile<K_TILES * TILE, THREADS>(base, w, tid);
  cp_async_commit();
  if constexpr (CI == 3) stage_patch10x10_ci3_to_sA(sX, reinterpret_cast<u64*>(sX + 16384), x, b, oh0, ow0, d.H, d.W, tid);
  else load_patch<CI, 10, THREADS>(reinterpret_cast<u32*>(sX), x, b, oh0, ow0, d.H, d.W, tid);
  cp_async_wait<0>();
  __syncthreads();

  u32 lo[8], hi[8], a[X_LIMBS][HALVES][4], zero[4];
  init_accumulators<false>(lo, hi, nullptr, 0, t);
  zero_words(zero);
  const uint64_t desc_b = make_desc_sw32(base);
  PatchWords<CI == 3 ? 16 : CI, 10> words;
  if constexpr (CI != 3) words.init(t, 0);
  #pragma unroll 1
  for (int step = wg; step < STEPS; step += WARPGROUPS) {
    const uint64_t b0 = desc_add(desc_b, static_cast<u32>(2 * step * TILE));
    if constexpr (CI != 3) words.step(step);
    unroll<8>([&](auto ic) {
      constexpr int i = decltype(ic)::value, q = i % X_LIMBS;
      wg_wait<X_LIMBS - 1>();
      if constexpr (CI == 3) {
        load_rA_sw32_ldsm(a[q][0], sX + i * 2048, tid);
      } else {
        words.template load<i>(a[q], sX, step);
      }
      fence_rA(a[q][0]);
      if constexpr (HALVES == 2) fence_rA(a[q][1]);
      wg_arrive();
      unroll<(8 - i < LEVELS) ? 8 - i : LEVELS>([&](auto jc) {
        constexpr int j = decltype(jc)::value;
        mma64_rs<16>(lo, hi, i + j, a[q][0], (HALVES == 2) ? a[q][HALVES - 1] : zero, desc_add(b0, j * PLANE), desc_add(b0, TILE + j * PLANE));
      });
      wg_commit();
    });
    #pragma unroll
    for (int r = 0; r < 8; ++r) keep(hi[r]);
  }
  wg_wait<0>();
  fence_regs(lo);

  u64 v[8];
  #pragma unroll
  for (int r = 0; r < 8; ++r) v[r] = (static_cast<u64>(hi[r]) << 32) | static_cast<u64>(lo[r]);
  if constexpr (WARPGROUPS > 1) {
    u64* parts = reinterpret_cast<u64*>(sX + S::X_BYTES);
    if (wg > 0 && wg < S::PARTS) {
      #pragma unroll
      for (int r = 0; r < 8; ++r) parts[(((wg - 1) * 8 + r) << 7) + t] = v[r];
    }
    __syncthreads();
    if (wg > 0) return;
    #pragma unroll
    for (int w = 0; w < S::PARTS - 1; ++w)
      #pragma unroll
      for (int r = 0; r < 8; ++r) v[r] += parts[((w * 8 + r) << 7) + t];
  }
  const bool vec_out = out_is_vec128_nhwc(out);
  #pragma unroll
  for (int cv = 0; cv < 4; ++cv) {
    int row, col;
    clayout_coord(t, cv << 1, row, col);
    const int oh = oh0 + (row >> 3), ow = ow0 + (row & 7);
    const int64_t pix = static_cast<int64_t>(b) * out.sN + static_cast<int64_t>(oh) * out.sH + static_cast<int64_t>(ow) * out.sW;
    store_pair_co_pub(out, pix, b, d.n, co0 + col, d.CO, v[2 * cv], v[2 * cv + 1], (oh < d.OH && ow < d.OW), vec_out, bias);
  }
}

// The other convolutions with public weights: one warpgroup for 64 consecutive output pixels and 16 channels. ONE_STEP: 1 x 1 filters, both shares of 32 pixels
// and their truncation. Else the steps of 64 columns are divided among splits blocks, which add their parts to the output with atomics.
template <class RNG, int LEVELS, bool ONE_STEP>
__global__ void __launch_bounds__(128)
conv_public_limb_kernel(Tensor4DView x, const s8* __restrict__ w_packed, Tensor4DMutView out, Conv2DDesc d, int log2_div, int splits, u64 seed, const int64_t* __restrict__ sd, int64_t sbase, const int64_t* __restrict__ bias) {
  constexpr int PLANE = 16 * 32, TILE = LEVELS * PLANE;
  MaskBlock<RNG> mblk;
  if constexpr (ONE_STEP) { if (sd) seed = static_cast<u64>(sd[sbase]); }
  extern __shared__ u8 smem[];
  u8* base = align256_smem(smem);
  const int tid = threadIdx.x, warp = tid >> 5, g = (tid & 31) >> 2, t4 = tid & 3, part = blockIdx.z, HW = d.OH * d.OW;
  const int m0 = static_cast<int>(blockIdx.y) << (ONE_STEP ? 5 : 6), co0 = static_cast<int>(blockIdx.x) * 16;
  const int k_tiles = ONE_STEP ? 1 : (d.CI * d.FH * d.FW + 31) >> 5, steps = (k_tiles + 1) >> 1, per = ONE_STEP ? 1 : (steps + splits - 1) / splits;
  const int first = ONE_STEP ? 0 : part * per, last = (first + per < steps) ? first + per : steps;
  if (first >= last) return;
  const s8* w = w_packed + static_cast<size_t>(blockIdx.x) * k_tiles * TILE;
  auto load_w = [&](int step, int slot) {
    const s8* src = w + static_cast<size_t>(2 * step) * TILE;
    cp_async_tile<TILE, 128>(base + slot * 2 * TILE, src, tid);
    if (2 * step + 1 < k_tiles) cp_async_tile<TILE, 128>(base + (slot * 2 + 1) * TILE, src + TILE, tid);
    cp_async_commit();
  };
  load_w(first, 0);

  const bool vec128 = in_is_vec128_nhwc(x);
  const int M = (ONE_STEP ? 1 : 2) * d.n * HW, mg0 = m0 + (warp << (ONE_STEP ? 3 : 4)) + g;
  const ImageRow r0 = image_row(mg0, M, HW, d, x.ptr, x.sN, 0LL);
  const ImageRow r1 = image_row(mg0 + (ONE_STEP ? 0 : 8), M, HW, d, x.ptr, x.sN, ONE_STEP ? static_cast<int64_t>(d.n) * x.sN : 0LL);
  u64 v[2][4][4];
  auto load_step = [&](int step) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) { if (2 * step + h < k_tiles) load_columns(v[h], x, d, r0, r1, 2 * step + h, t4, vec128); }
  };
  load_step(first);
  cp_async_wait<0>();
  __syncthreads();

  constexpr int HALVES = ONE_STEP ? 1 : 2;
  u32 lo[8], hi[8], a[8][2][4], zero[4];
  init_accumulators<false>(lo, hi, nullptr, 0, tid);
  zero_words(zero);
  const uint64_t desc_b = make_desc_sw32(base);
  #pragma unroll 1
  for (int step = first; step < last; ++step) {
    split_limbs(a, 0, v[0]);
    if constexpr (!ONE_STEP) {
      if (2 * step + 1 < k_tiles) split_limbs(a, 1, v[1]);
      else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) zero_words(a[i][1]);
      }
    }
    fence_limbs<HALVES>(a);
    if (step > first) { cp_async_wait<0>(); __syncthreads(); }
    const int slot = (step - first) & 1;
    const uint64_t b0 = desc_add(desc_b, static_cast<u32>(slot * 2 * TILE));
    wg_arrive();
    unroll<8>([&](auto ic) {
      constexpr int i = decltype(ic)::value;
      unroll<(8 - i < LEVELS) ? 8 - i : LEVELS>([&](auto jc) {
        constexpr int j = decltype(jc)::value;
        mma64_rs<16>(lo, hi, i + j, a[i][0], ONE_STEP ? zero : a[i][1], desc_add(b0, j * PLANE), desc_add(b0, TILE + j * PLANE));
      });
      if constexpr (i == 0) { if (step + 1 < last) { load_w(step + 1, slot ^ 1); load_step(step + 1); } }
    });
    wg_commit();
    #pragma unroll
    for (int r = 0; r < 8; ++r) keep(hi[r]);
    wg_wait<0>();
    fence_regs(lo);
    fence_limbs<HALVES>(a);
  }

  const bool vec_out = out_is_vec128_nhwc(out);
  auto word = [&](int r) { return (static_cast<u64>(hi[r]) << 32) | static_cast<u64>(lo[r]); };
  if constexpr (ONE_STEP) {
    if (mg0 >= M) return;
    const int b = mg0 / HW, hw = mg0 - b * HW, oh = hw / d.OW, ow = hw - oh * d.OW;
    const u64 e_pix = (static_cast<u64>(b) * d.OH + oh) * d.OW + ow;
    const int64_t o0 = static_cast<int64_t>(b) * out.sN + static_cast<int64_t>(oh) * out.sH + static_cast<int64_t>(ow) * out.sW, o1 = o0 + static_cast<int64_t>(d.n) * out.sN;
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int co = co0 + (c << 3) + (t4 << 1);
      u64 z[2][2] = {{0ULL, 0ULL}, {0ULL, 0ULL}};
      #pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int r = (c << 2) + e;
        if (co + e < d.CO) {
          long long q0 = static_cast<long long>(word(r)), q1 = static_cast<long long>(word(r + 2));
          ts::ts_biased_pair<RNG>(mblk, seed, e_pix * static_cast<u64>(d.CO) + static_cast<u64>(co + e), word(r), word(r + 2), log2_div, &q0, &q1);
          z[0][e] = static_cast<u64>(q0) + (bias ? static_cast<u64>(bias[co + e]) : 0ULL);
          z[1][e] = static_cast<u64>(q1);
        }
      }
      store_pair_co(out, o0, co, d.CO, z[0][0], z[0][1], true, vec_out);
      store_pair_co(out, o1, co, d.CO, z[1][0], z[1][1], true, vec_out);
    }
  } else {
    #pragma unroll
    for (int cv = 0; cv < 4; ++cv) {
      int row, col;
      clayout_coord(tid, cv << 1, row, col);
      const int mg = m0 + row, co = co0 + col;
      if (mg < M) {
        const int b = mg / HW, hw = mg - b * HW, oh = hw / d.OW, ow = hw - oh * d.OW;
        const u64 z0 = word(2 * cv), z1 = word(2 * cv + 1);
        if (co < d.CO) store_pub_elem<1>(out, nullptr, b, co, oh, ow, d, part, z0, bias);
        if (co + 1 < d.CO) store_pub_elem<1>(out, nullptr, b, co + 1, oh, ow, d, part, z1, bias);
      }
    }
  }
}

// Launches of the kernels with masked weights
typedef void (*Launch)(const Conv2DDesc&, Tensor4DView, const u8*, Tensor4DMutView, const int64_t* seeds);
template <class RNG, int CO_TILE, int CI, int PAIRS, int RING, int BLOCKS, int X_LIMBS, bool LATE_MASKS>
void launch_3x3(const Conv2DDesc& d, Tensor4DView x, const u8* w, Tensor4DMutView out, const int64_t* seeds) {
  const auto kernel = conv3x3_limb_kernel<RNG, CO_TILE, CI, PAIRS, RING, BLOCKS, X_LIMBS, LATE_MASKS>;
  const int smem = 256 + Memory3x3<CO_TILE, CI, PAIRS, RING>::BYTES, patches = ((d.OH + 8 * PAIRS - 1) / (8 * PAIRS)) * ((d.OW + 7) / 8);
  ensure_dyn_smem(kernel, smem);
  kernel<<<dim3((d.CO + CO_TILE - 1) / CO_TILE, d.n * patches), PAIRS * 256, smem>>>(x, w, out, d, 0, seeds, 0);
}
template <class RNG, int CO_TILE, int K_TILES, int RING, int BLOCKS, int X_LOADS, bool LATE_MASKS>
void launch_other(const Conv2DDesc& d, Tensor4DView x, const u8* w, Tensor4DMutView out, const int64_t* seeds) {
  const auto kernel = conv_limb_kernel<RNG, CO_TILE, K_TILES, RING, BLOCKS, X_LOADS, LATE_MASKS>;
  const int smem = 256 + Weights<2 * CO_TILE, RING, K_TILES>::BYTES + 512 * CO_TILE;
  ensure_dyn_smem(kernel, smem);
  kernel<<<dim3((d.CO + CO_TILE - 1) / CO_TILE, (d.n * d.OH * d.OW + 63) / 64), 256, smem>>>(x, w, out, d, 0, seeds, 0);
}
template <int CO_TILE>
void pack_weights(const Conv2DDesc& d, Filter4DView w, u8* packed, const int64_t* seeds) {
  const int groups = (d.CO + CO_TILE - 1) / CO_TILE * CO_TILE * ((d.CI * d.FH * d.FW + 31) / 32 * 4);
  conv_prep_w_ss_u8_kernel<PhiloxStream, CO_TILE><<<(groups + 127) / 128, 128>>>(w, d.CO, d.CI, d.FH, d.FW, packed, 0, seeds, 0, false);
}

// Launches of the kernels with public weights
template <int CI, int LEVELS, int WARPGROUPS, int X_LIMBS>
void launch_public_3x3(const Conv2DDesc& d, Tensor4DView x, const s8* w, Tensor4DMutView out, const int64_t*) {
  const auto kernel = conv3x3_public_limb_kernel<CI, LEVELS, WARPGROUPS, X_LIMBS>;
  const int smem = 256 + MemoryPublic<CI, LEVELS, WARPGROUPS>::BYTES;
  ensure_dyn_smem(kernel, smem);
  kernel<<<dim3((d.CO + 15) / 16, ((d.OH + 7) / 8) * ((d.OW + 7) / 8), 2 * d.n), WARPGROUPS * 128, smem>>>(x, w, out, d, nullptr);
}
template <int LEVELS>
void launch_public_split(const Conv2DDesc& d, Tensor4DView x, const s8* w, Tensor4DMutView out, const int64_t*) {
  const auto kernel = conv_public_limb_kernel<NoDrawStream, LEVELS, false>;
  const int k_tiles = (d.CI * d.FH * d.FW + 31) / 32, steps = (k_tiles + 1) / 2, smem = 256 + 4 * LEVELS * 512;
  ensure_dyn_smem(kernel, smem);
  cudaMemsetAsync(out.ptr, 0, 2ULL * d.n * d.OH * d.OW * d.CO * sizeof(int64_t), 0);
  kernel<<<dim3((d.CO + 15) / 16, (2 * d.n * d.OH * d.OW + 63) / 64, steps), 128, smem>>>(x, w, out, d, 0, steps, 0, nullptr, 0, nullptr);
}
template <int LEVELS>
void launch_public_1x1(const Conv2DDesc& d, Tensor4DView x, const s8* w, Tensor4DMutView out, const int64_t* seeds) {
  const auto kernel = conv_public_limb_kernel<PhiloxStream, LEVELS, true>;
  const int smem = 256 + 4 * LEVELS * 512;
  ensure_dyn_smem(kernel, smem);
  kernel<<<dim3((d.CO + 15) / 16, (d.n * d.OH * d.OW + 31) / 32), 128, smem>>>(x, w, out, d, 16, 1, 0, seeds, 0, nullptr);
}

std::string shape(const Conv2DDesc& d) {
  char s[64];
  snprintf(s, sizeof(s), "%dx%d %dx%d %dx%ds%d", d.CI, d.CO, d.H, d.W, d.FH, d.FW, d.sh);
  return s;
}
double time(const std::function<void()>& f, int warmup, int runs) { return median_us({f}, warmup, runs)[0]; }

struct Data {
  size_t nx, nw, no;
  Buffer<int64_t> x, w, expected, out, seeds;
  Tensor4DView xv; Filter4DView wv; Tensor4DMutView ev, ov;
  explicit Data(const Conv2DDesc& d)
      : nx((size_t)d.n * d.CI * d.H * d.W), nw((size_t)d.CO * d.CI * d.FH * d.FW), no((size_t)d.n * d.CO * d.OH * d.OW), x(2 * nx), w(2 * nw), expected(2 * no), out(2 * no), seeds(4),
        xv(make_view_nhwc(x, 2 * d.n, d.CI, d.H, d.W)), wv(make_filter_ohwi(w, 2 * d.CO, d.CI, d.FH, d.FW)), ev(make_mut_nhwc(expected, 2 * d.n, d.CO, d.OH, d.OW)), ov(make_mut_nhwc(out, 2 * d.n, d.CO, d.OH, d.OW)) {
    const int64_t s[4] = {1, 2, 3, 4};
    check(cudaMemcpy(seeds, s, sizeof(s), cudaMemcpyHostToDevice));
    shares(x, nx, 1); shares(w, nw, 2);
  }
};

// Software kernel of the other convolutions with masked weights: 64 output pixels and 16 channels per block, one share of x after the other, no truncation
__global__ void __launch_bounds__(128)
conv_software_kernel(Tensor4DView x, const u8* __restrict__ w_packed, Tensor4DMutView out, Conv2DDesc d, u64 seed_s, const int64_t* __restrict__ sd, int64_t sbase, int, u64) {
  MaskBlock<PhiloxStream> mblk;
  if (sd) seed_s = static_cast<u64>(sd[sbase + 1]);
  extern __shared__ u8 smem[];
  u8* base = align256_smem(smem + mask_smem<PhiloxStream>::words * sizeof(unsigned int));
  const int tid = threadIdx.x, bx = blockIdx.x, by = blockIdx.y, m0 = by << 6, co0 = bx << 4;
  u32 *s_lo = reinterpret_cast<u32*>(base + 16384), *s_hi = reinterpret_cast<u32*>(base + 16384 + 4096);
  const u64 key = (static_cast<u64>(by) * gridDim.x + bx) * 128ULL + static_cast<u64>(tid);
  const int K_tiles = (d.CI * d.FH * d.FW + 31) >> 5, warp = tid >> 5, g = (tid & 31) >> 2, t4 = tid & 3, HW = d.OH * d.OW, M = d.n * HW;
  const u8* w = w_packed + static_cast<size_t>(bx) * K_tiles * 8192;
  const bool vec128 = in_is_vec128_nhwc(x);
  const Im2ColRowInfo r0 = make_im2col_row(m0 + (warp << 4) + g, M, HW, d, x.sN), r1 = make_im2col_row(m0 + (warp << 4) + g + 8, M, HW, d, x.sN);
  // Two neighboring channels of an output pixel
  auto store = [&](int first_image, int pair, u64 z0, u64 z1, bool vec_out) {
    const int m = m0 + (warp << 4) + g + ((pair & 1) << 3);
    if (m >= M) return;
    const int b = m / HW, hw = m - b * HW, oh = hw / d.OW, ow = hw - oh * d.OW;
    const int64_t pixel = static_cast<int64_t>(first_image + b) * out.sN + static_cast<int64_t>(oh) * out.sH + static_cast<int64_t>(ow) * out.sW;
    store_pair_co(out, pixel, co0 + ((pair >> 1) << 3) + (t4 << 1), d.CO, z0, z1, true, vec_out);
  };
  if (K_tiles == 1) { cp_async_tile<8192, 128>(base, w, tid); cp_async_commit(); }
  #pragma unroll 1
  for (int share = 0; share < 2; ++share) {
    u32 S[8][16];
    const int64_t share_off = share ? static_cast<int64_t>(d.n) * x.sN : 0LL;
    run_kloop_im2col_ss_rs_n32<128>(S, base, base + 8192, x, w, d, r0, r1, share_off, K_tiles, K_tiles == 1 && share == 1, K_tiles == 1 && share == 0, tid, t4, vec128);
    u64 a[8], b[8];
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
      a[q] = horner_u32_to_u64(S[0][q], S[1][q], S[2][q], S[3][q], S[4][q], S[5][q], S[6][q], S[7][q]);
      b[q] = horner_u32_to_u64(S[0][q + 8], S[1][q + 8], S[2][q + 8], S[3][q + 8], S[4][q + 8], S[5][q + 8], S[6][q + 8], S[7][q + 8]);
    }
    const bool vec_out = out_is_vec128_nhwc(out);
    if (share == 0) {
      PhiloxStream st;
      mask_init(&st, mblk, seed_s, key, 0);
      #pragma unroll
      for (int pair = 0; pair < 4; ++pair) {
        u64 z[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int q = 2 * pair + i;
          const u64 s = random_u64(&st);
          z[i] = opaque_add_u64(a[q], s);
          const u64 masked = opaque_sub_u64(b[q], s);
          s_lo[(q << 7) + tid] = static_cast<u32>(masked);
          s_hi[(q << 7) + tid] = static_cast<u32>(masked >> 32);
        }
        store(0, pair, z[0], z[1], vec_out);
      }
      __syncthreads();
    } else {
      #pragma unroll
      for (int pair = 0; pair < 4; ++pair) {
        u64 z[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int q = 2 * pair + i;
          const u64 masked = (static_cast<u64>(s_hi[(q << 7) + tid]) << 32) | static_cast<u64>(s_lo[(q << 7) + tid]);
          z[i] = opaque_add_u64(pin_bar_u64(opaque_add_u64(masked, a[q])), b[q]);
        }
        store(d.n, pair, z[0], z[1], vec_out);
      }
    }
  }
}

// Weights and software kernel of the training. Like the kernels with limb accumulation, they do not truncate.
void launch_software(const Conv2DDesc& d, Tensor4DView x, Filter4DView w, u8* packed, Tensor4DMutView out, const int64_t* seeds) {
  launch_conv_prep_w_ss_u8(w, d.CO, d.CI, d.FH, d.FW, packed, 0, seeds, 0, 0);
  const auto launch = [&](auto kernel, dim3 grid, int bytes) {
    const int smem = total_dyn_smem_bytes<PhiloxStream>(bytes);
    ensure_dyn_smem(kernel, smem);
    kernel<<<grid, 128, smem>>>(x, packed, out, d, 0, seeds, 0, 0, 0);
  };
  const int co_tiles = (d.CO + 15) / 16;
  const dim3 patches(co_tiles, (d.OH + 7) / 8 * ((d.OW + 7) / 8), d.n);
  if (d.FH != 3 || d.sh != 1) launch(conv_software_kernel, dim3(co_tiles, (d.n * d.OH * d.OW + 63) / 64), 16384 + 8192);
  else if (d.CI == 3) launch(conv3x3_ss_tc_wgmma_kernel<PhiloxStream, 3>, patches, 35328);
  else if (d.CI == 16) launch(conv3x3_ss_tc_wgmma_kernel<PhiloxStream, 16>, patches, 16384 + 12800 + 8192);
  else if (d.CI == 32) launch(conv3x3_ss_tc_wgmma_kernel<PhiloxStream, 32>, patches, 16384 + 25600 + 8192);
  else launch(conv3x3_ss_tc_wgmma_kernel<PhiloxStream, 64>, patches, 16384 + 25600 + 8192);
}

void run_training(Conv2DDesc d, int calls, int co_tile, Launch masked, Launch unmasked) {
  Data m(d);
  Buffer<u8> packed(conv_ss_packed_w_bytes(d.CO, d.CI, d.FH, d.FW)), packed_limb(conv_ss_packed_w_bytes(d.CO, d.CI, d.FH, d.FW));
  const auto software = [&] { launch_software(d, m.xv, m.wv, packed, m.ev, m.seeds); };
  const auto weights = [&] { (co_tile == 64 ? pack_weights<64> : co_tile == 32 ? pack_weights<32> : pack_weights<16>)(d, m.wv, packed_limb, m.seeds); };
  const auto with_masks = [&] { masked(d, m.xv, packed_limb, m.ov, m.seeds); };
  const auto without_masks = [&] { unmasked(d, m.xv, packed_limb, m.ov, m.seeds); };
  const auto limb = [&] { weights(); with_masks(); };
  if (EXACT) {
    software(); limb();
    printf("training %s: %d of %zu outputs differ\n", shape(d).c_str(), different(m.expected, m.out, m.no, m.no), m.no);
    return;
  }
  const double s0 = time(software, 10, 40), l0 = time(limb, 10, 40), l1 = time(limb, 10, 40), s1 = time(software, 10, 40);
  const double w0 = time(weights, 10, 40), a0 = time(with_masks, 10, 40), b0 = time(without_masks, 10, 40), b1 = time(without_masks, 10, 40), a1 = time(with_masks, 10, 40), w1 = time(weights, 10, 40);
  // Parts: weights, kernel without masks, and the time of the masks
  printf("training,%s,,%d,%.3f,%.3f,%.3f\n", shape(d).c_str(), calls, (s0 + s1) / 2, (l0 + l1) / 2, (w0 + w1) / 2 + (b0 + b1) / 2 + std::max(0.0, (a0 + a1 - b0 - b1) / 2));
}

// splits: division of K among warpgroups or blocks in the fastest form of the software
template <class F>
void run_inference(Conv2DDesc d, int levels, int calls, int splits, F launch) {
  Data m(d);
  Buffer<int8_t> packed(conv_pub_packed_w_bytes(d.CO, d.CI, d.FH, d.FW, levels));
  std::mt19937_64 rng(1);
  std::uniform_int_distribution<int64_t> value(levels == 2 ? -32896 : -8421504, levels == 2 ? 32639 : 8355711);
  std::vector<int64_t> w(m.nw);
  for (auto& v : w) v = value(rng);
  check(cudaMemcpy(m.w, w.data(), w.size() * 8, cudaMemcpyHostToDevice));
  launch_conv_prep_w_pub_s8(m.wv, d.CO, d.CI, d.FH, d.FW, levels, packed, 0);
  const int log2_div = d.FH == 1 ? 16 : 0;
  const auto software = [&] { launch_conv_pub_tc_wgmma(m.xv, packed, levels, m.ev, d, log2_div, splits, 0, m.seeds, 0, 0); };
  const auto limb = [&] { launch(d, m.xv, packed, m.ov, m.seeds); };
  if (EXACT) {
    software(); limb();
    printf("inference %s, %d limbs: %d of %zu outputs differ\n", shape(d).c_str(), levels, different(m.expected, m.out, m.no, m.no, 0, ~0ULL, log2_div ? 1 : 0), m.no);
    return;
  }
  const double s0 = time(software, 20, 80), l0 = time(limb, 20, 80), l1 = time(limb, 20, 80), s1 = time(software, 20, 80);
  printf("inference,%s,%d,%d,%.3f,%.3f,\n", shape(d).c_str(), levels, calls, (s0 + s1) / 2, (l0 + l1) / 2);
}
}  // namespace limb

#define FORMS(launch, ...) launch<PhiloxStream, __VA_ARGS__>, launch<NoDrawStream, __VA_ARGS__>
int main() {
  using namespace limb;
  maskedml_knob_set("MASKEDML_MASK_RNG", "philox");
  if (!EXACT) puts("phase,channels_image_filter,limb_levels,calls,software,latc,latc_parts");
  // Images, input and output channels, height and width, filter, strides, padding
  const Conv2DDesc c1 = make_conv_desc(1, 3, 16, 32, 32, 3, 3, 1, 1, 1, 1), c2 = make_conv_desc(1, 16, 16, 32, 32, 3, 3, 1, 1, 1, 1), c4 = make_conv_desc(1, 32, 32, 16, 16, 3, 3, 1, 1, 1, 1),
                   c7 = make_conv_desc(1, 64, 64, 8, 8, 3, 3, 1, 1, 1, 1);
  run_inference(c1, 2, 1, 1, launch_public_3x3<3, 2, 1, 4>);
  run_inference(c2, 2, 3, 5, launch_public_3x3<16, 2, 4, 4>);
  run_inference(make_conv_desc(1, 16, 32, 32, 32, 3, 3, 2, 2, 1, 1), 2, 1, 5, launch_public_split<2>);
  run_inference(c4, 2, 3, 1, launch_public_3x3<32, 2, 6, 2>);
  run_inference(make_conv_desc(1, 16, 32, 32, 32, 1, 1, 2, 2, 0, 0), 2, 1, 1, launch_public_1x1<2>);
  run_inference(make_conv_desc(1, 32, 64, 16, 16, 3, 3, 2, 2, 1, 1), 2, 1, 9, launch_public_split<2>);
  run_inference(c7, 2, 3, 1, launch_public_3x3<64, 2, 5, 2>);
  run_inference(make_conv_desc(1, 32, 64, 16, 16, 1, 1, 2, 2, 0, 0), 2, 1, 1, launch_public_1x1<2>);
  run_inference(c2, 3, 3, 1, launch_public_3x3<16, 3, 4, 4>);
  run_inference(c4, 3, 2, 1, launch_public_3x3<32, 3, 6, 2>);
  run_inference(c7, 3, 2, 1, launch_public_3x3<64, 3, 5, 2>);

  run_training(make_conv_desc(128, 3, 16, 32, 32, 3, 3, 1, 1, 1, 1), 1, 16, FORMS(launch_3x3, 16, 3, 1, -1, 3, 2, false));
  run_training(make_conv_desc(128, 16, 16, 32, 32, 3, 3, 1, 1, 1, 1), 12, 16, FORMS(launch_3x3, 16, 16, 2, -1, 2, 2, true));
  run_training(make_conv_desc(128, 16, 32, 32, 32, 3, 3, 2, 2, 1, 1), 1, 32, FORMS(launch_other, 32, 5, -1, 1, DURING, true));
  run_training(make_conv_desc(128, 16, 32, 32, 32, 1, 1, 2, 2, 0, 0), 1, 32, FORMS(launch_other, 32, 1, -1, 2, BOTH, false));
  run_training(make_conv_desc(128, 32, 32, 16, 16, 3, 3, 1, 1, 1, 1), 10, 32, FORMS(launch_3x3, 32, 32, 1, 1, 2, 3, false));
  run_training(make_conv_desc(128, 32, 64, 16, 16, 3, 3, 2, 2, 1, 1), 1, 64, FORMS(launch_other, 64, 9, 0, 1, HALF, false));
  run_training(make_conv_desc(128, 64, 64, 8, 8, 3, 3, 1, 1, 1, 1), 10, 64, FORMS(launch_3x3, 64, 64, 1, 1, 1, 3, false));
  run_training(make_conv_desc(128, 32, 64, 16, 16, 1, 1, 2, 2, 0, 0), 1, 32, FORMS(launch_other, 32, 1, -1, 2, BOTH, false));
  run_training(make_conv_desc(128, 64, 32, 9, 9, 2, 2, 1, 1, 0, 0), 1, 32, FORMS(launch_other, 32, 8, -1, 1, DURING, true));
  run_training(make_conv_desc(128, 64, 32, 9, 8, 2, 1, 1, 1, 0, 0), 1, 32, FORMS(launch_other, 32, 4, -1, 1, DURING, true));
  run_training(make_conv_desc(128, 64, 32, 8, 9, 1, 2, 1, 1, 0, 0), 1, 32, FORMS(launch_other, 32, 4, -1, 1, DURING, true));
  run_training(make_conv_desc(128, 64, 32, 8, 8, 1, 1, 1, 1, 0, 0), 2, 32, FORMS(launch_other, 32, 2, -1, 1, DURING, false));
  run_training(make_conv_desc(128, 32, 16, 17, 17, 2, 2, 1, 1, 0, 0), 1, 16, FORMS(launch_other, 16, 4, -1, 2, HALF, false));
  run_training(make_conv_desc(128, 32, 16, 17, 16, 2, 1, 1, 1, 0, 0), 1, 16, FORMS(launch_other, 16, 2, -1, 2, BOTH, false));
  run_training(make_conv_desc(128, 32, 16, 16, 17, 1, 2, 1, 1, 0, 0), 1, 16, FORMS(launch_other, 16, 2, -1, 2, BOTH, false));
  run_training(make_conv_desc(128, 32, 16, 16, 16, 1, 1, 1, 1, 0, 0), 2, 16, FORMS(launch_other, 16, 1, -1, 2, HALF, false));
}
