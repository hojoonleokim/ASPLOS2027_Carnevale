// Weight gradients of the convolutions of ResNet-20 (training, batches of 128): software kernel and kernel with 64-bit limb accumulation.
// Rows of the product: share, input channel, position in the filter. Columns: share, output channel. K: image, output pixel.
// A block computes 64 rows for one part of K; another kernel adds the parts and truncates (second table).
#include "wgrad_tc_wgmma.cu"
#include "limb_accumulation.cuh"

MASKEDML_AES_ROOT_DEFINE

namespace limb {
using namespace nonllm_tc;

__device__ __forceinline__ void fence_async(bool needed) {
  if (needed) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

// put(l, limb l of the words w0 ... w3)
template <class Put>
__device__ __forceinline__ void split_words(u32 w0, u32 w1, u32 w2, u32 w3, Put&& put) {
  const u32 p01_e = __byte_perm(w0, w1, 0x6240u);
  const u32 p23_e = __byte_perm(w2, w3, 0x6240u);
  put(0, __byte_perm(p01_e, p23_e, 0x5410u));
  put(2, __byte_perm(p01_e, p23_e, 0x7632u));
  const u32 p01_o = __byte_perm(w0, w1, 0x7351u);
  const u32 p23_o = __byte_perm(w2, w3, 0x7351u);
  put(1, __byte_perm(p01_o, p23_o, 0x5410u));
  put(3, __byte_perm(p01_o, p23_o, 0x7632u));
}

// One limb of A with the limbs 0 ... n - 1 of B, whose columns 0-31 and 32-63 are at b0 and b1; w: exponent of the first product
template <int NT>
__device__ __forceinline__ void limb_times_b(u32* lo, u32* hi, int w, int n, const u32 (&a0)[4], const u32 (&a1)[4], uint64_t b0, uint64_t b1) {
  #pragma unroll
  for (int j = 0; j < n; ++j)
    mma64_rs<NT, false>(lo, hi, w + j, a0, a1, desc_add_bytes(b0, static_cast<u32>(j) * (NT * 32)), desc_add_bytes(b1, static_cast<u32>(j) * (NT * 32)));
}

__device__ __forceinline__ void fence_a(u32 (&a0)[4][4], u32 (&a1)[4][4]) {
  #pragma unroll
  for (int i = 0; i < 4; ++i) { fence_rA(a0[i]); fence_rA(a1[i]); }
}

template <int N>
__device__ __forceinline__ void init_accumulators(u32 (&lo)[N], u32 (&hi)[N]) {
  #pragma unroll
  for (int r = 0; r < N; ++r) lo[r] = 0u;
  init_high_words(hi);
  fence_regs(lo);
}

// Shared memory for 3 x 3 filters: packed errors (B), then a ring of image rows with 16 channels. A tile has 64 columns of K, i.e. 64 output pixels.
// NT = 32: two complete tiles of B. NT = 64: limbs 0-3 of two tiles (stride 1) or one (stride 2), then limbs 4-7 of one tile.
template <int NT, int HW, int STRIDE>
struct Memory {
  static constexpr int OW = HW / STRIDE, TILES = OW * OW / 64, LOG2_TILES = (TILES == 16) ? 4 : (TILES == 4) ? 2 : 0;
  static constexpr int B_BYTES = (NT == 32 ? 4 : STRIDE == 1 ? 3 : 2) * NT * 256;
  static constexpr int ROWS = (STRIDE == 1) ? (HW == 8 ? 16 : 8) : (HW == 32 ? 9 : 16), ROW_BYTES = HW * 16 * 8;
  static constexpr int BYTES = B_BYTES + ROWS * ROW_BYTES;
};

template <int HW, int STRIDE>
__device__ __forceinline__ int ring_row(int img, int h) {
  if constexpr (HW == 8) return ((img & 1) << 3) | h;
  else if constexpr (STRIDE == 1) return h & 7;
  else if constexpr (HW == 32) return ((h & 7) == 7) ? (7 + ((h >> 3) & 1)) : (h & 7);
  else return h;
}

__device__ __forceinline__ void copy16(u32 to, const void* from) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(to), "l"(from) : "memory");
}

// Image rows for a tile (first), or those that the next tile needs in addition. Channels c0 ... c0 + 7 of share sh0 and, if two, c1 ... c1 + 7 of share sh1
template <int CI, int HW, int STRIDE>
__device__ __forceinline__ void copy_image_rows(u32 ring, u32 tile, bool first, const int64_t* __restrict__ x, int n, int sh0, int c0, int sh1, int c1, bool two, int tid) {
  using S = Memory<64, HW, STRIDE>;
  const int img_i = static_cast<int>(tile >> S::LOG2_TILES);
  const int t = static_cast<int>(tile & (S::TILES - 1));
  int img = img_i, hb = 0, he = 0;
  if (first) {
    if constexpr (STRIDE == 1 && HW == 32) {
      hb = (t > 0) ? ((t << 1) - 1) : 0;
      he = (t < 15) ? ((t << 1) + 3) : 32;
    } else if constexpr (STRIDE == 1 && HW == 16) {
      const int h0 = t << 2;
      hb = (h0 > 0) ? (h0 - 1) : 0;
      he = (h0 + 4 < 16) ? (h0 + 5) : 16;
    } else if constexpr (STRIDE == 2 && HW == 32) {
      const int h0 = t << 3;
      hb = (h0 > 0) ? (h0 - 1) : 0;
      he = h0 + 8;
    } else {
      hb = 0; he = HW;
    }
  } else {
    if constexpr (STRIDE == 1 && HW == 32) {
      if (t <= 13)      { hb = (t << 1) + 3; he = hb + 2; }
      else if (t == 14) { hb = 31; he = 32; }
      else              { img = img_i + 1; hb = 0; he = 3; }
    } else if constexpr (STRIDE == 1 && HW == 16) {
      if (t <= 1)      { hb = (t << 2) + 5; he = hb + 4; }
      else if (t == 2) { hb = 13; he = 16; }
      else             { img = img_i + 1; hb = 0; he = 5; }
    } else if constexpr (STRIDE == 2 && HW == 32) {
      if (t < 3) { hb = (t + 1) << 3; he = hb + 8; }
      else       { img = img_i + 1; hb = 0; he = 8; }
    } else {
      img = img_i + 1; hb = 0; he = HW;
    }
  }

  if constexpr (HW == 8) {
    const int half = tid >> 6;
    const int i = tid & 63;
    const int ck = i >> 5;
    const int w = (i & 31) >> 2;
    const int cp = i & 3;
    if (ck == 0 || two) {
      const int sh = ck ? sh1 : sh0;
      const int c = ck ? c1 : c0;
      const int64_t* from = x + static_cast<long long>(sh * n + img) * (8 * 8 * CI) + c + w * CI + (cp << 1);
      const int sw = ((ck << 2) | cp) ^ w;
      #pragma unroll
      for (int step = 0; step < 4; ++step) {
        const int hh = half + (step << 1);
        const int row = ring_row<HW, STRIDE>(img, hh);
        const int sw3 = sw ^ ((row & 3) << 1);
        copy16(ring + static_cast<u32>(row) * S::ROW_BYTES + (static_cast<u32>((w << 4) | (sw3 << 1)) << 3), from + static_cast<long long>(hh) * (8 * CI));
      }
    }
  } else if constexpr (HW == 16) {
    const int ck = (tid >= 64) ? 1 : 0;
    const int i = ck ? (tid - 64) : tid;
    if (i < 64 && (ck == 0 || two)) {
      const int sh = ck ? sh1 : sh0;
      const int c = ck ? c1 : c0;
      const int w = i >> 2, cp = i & 3;
      const int64_t* from = x + static_cast<long long>(sh * n + img) * (HW * HW * CI) + c + w * CI + (cp << 1);
      const int sw = ((ck << 2) | cp) ^ (w & 7) ^ ((w >> 3) & 3);
      const int begin = (STRIDE == 2) ? 0 : hb, end = (STRIDE == 2) ? 16 : he;
      #pragma unroll (STRIDE == 2 ? 2 : 1)
      for (int hh = begin; hh < end; ++hh) {
        const int row = ring_row<HW, STRIDE>(img, hh);
        const int sw3 = sw ^ ((row & 3) << 1);
        copy16(ring + static_cast<u32>(row) * S::ROW_BYTES + (static_cast<u32>((w << 4) | (sw3 << 1)) << 3), from + static_cast<long long>(hh) * (HW * CI));
      }
    }
  } else {
    const int w = tid >> 2, cp = tid & 3;
    const int w_sw = (w & 7) ^ ((w >> 3) & 3);
    const int rows = he - hb;
    const int total = two ? (rows * 2) : rows;
    #pragma unroll 1
    for (int it = 0; it < total; ++it) {
      const int ck = (it >= rows) ? 1 : 0;
      const int hh = hb + (ck ? (it - rows) : it);
      const int sh = ck ? sh1 : sh0;
      const int c = ck ? c1 : c0;
      const int row = ring_row<HW, STRIDE>(img, hh);
      const int sw3 = ((ck << 2) | cp) ^ w_sw ^ ((row & 3) << 1);
      copy16(ring + static_cast<u32>(row) * S::ROW_BYTES + (static_cast<u32>((w << 4) | (sw3 << 1)) << 3),
             x + (static_cast<long long>(sh * n + img) * HW + hh) * (HW * CI) + c + w * CI + (cp << 1));
    }
  }
}

// Low (word 0) or high (word 1) halves of one row of A, for the columns of this thread in one half of a tile. meta describes the row (nhwc_ring_encode_row).
// PACKED: for the kernels that keep two descriptions in one word; only the order of the operations differs.
template <int HW, int STRIDE, bool PACKED = false>
__device__ __forceinline__ void load_row(const u64* ring, u32 meta, int img, int half, int tid, int word, u32 (&a)[4][4], int slot) {
  constexpr int OW = HW / STRIDE;
  const int t4 = tid & 3;
  const bool valid = (meta & 1u) != 0u;
  const int chunk = static_cast<int>((meta >> 1) & 1u);
  const int c = static_cast<int>((meta >> 2) & 7u);
  const int dh = static_cast<int>((meta >> 5) & 3u) - 1;
  const int dw = static_cast<int>((meta >> 7) & 3u) - 1;
  const int pair = PACKED ? static_cast<int>((((meta >> 1) & 1u) << 2) | ((meta >> 3) & 3u)) : (chunk << 2) | (c >> 1);
  const int odd = PACKED ? static_cast<int>((meta >> 2) & 1u) : c & 1;
  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    int oh, ow;
    if constexpr (OW == 32)      { oh = half; ow = (h << 4) + (t4 << 2); }
    else if constexpr (OW == 16) { oh = (half << 1) + h; ow = (t4 << 2); }
    else                         { oh = (half << 2) + (h << 1) + (t4 >> 1); ow = (t4 & 1) << 2; }
    const int hh = oh * STRIDE + dh;
    const bool h_ok = valid && (static_cast<unsigned>(hh) < static_cast<unsigned>(HW));
    const int row = h_ok ? ring_row<HW, STRIDE>(img, hh) : 0;
    const int row_sw = PACKED ? 0 : (row & 3) << 1;
    const u32* from = reinterpret_cast<const u32*>(ring + static_cast<size_t>(row) * (HW * 16)) + word;
    const int pair_sw = PACKED ? pair ^ ((row & 3) << 1) : pair;
    u32 v[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int w = (ow + q) * STRIDE + dw;
      if (h_ok && (static_cast<unsigned>(w) < static_cast<unsigned>(HW))) {
        const int sw = pair_sw ^ (w & 7) ^ ((w >> 3) & 3) ^ row_sw;
        v[q] = from[((w << 4) | (sw << 1) | odd) << 1];
      } else {
        v[q] = 0u;
      }
    }
    split_words(v[0], v[1], v[2], v[3], [&](int l, u32 limb) { a[l][(h << 1) | slot] = limb; });
  }
}

template <int HW, int STRIDE>
__device__ __forceinline__ void load_a(const u64* ring, u32 meta0, u32 meta1, int img, int half, int tid, int word, u32 (&a0)[4][4], u32 (&a1)[4][4]) {
  load_row<HW, STRIDE>(ring, meta0, img, half, tid, word, a0, 0);
  load_row<HW, STRIDE>(ring, meta1, img, half, tid, word, a0, 1);
  load_row<HW, STRIDE>(ring, meta0, img, half + 1, tid, word, a1, 0);
  load_row<HW, STRIDE>(ring, meta1, img, half + 1, tid, word, a1, 1);
}

// The same with both descriptions in one word
template <int HW, int STRIDE>
__device__ __forceinline__ void load_a(const u64* ring, u32 meta, int img, int half, int tid, int word, u32 (&a)[4][4]) {
  #pragma unroll
  for (int r = 0; r < 2; ++r) load_row<HW, STRIDE, true>(ring, (r == 0) ? (meta & 0xFFFFu) : (meta >> 16), img, half, tid, word, a, r);
}

// Limbs 0-3 (HALF 0) or 4-7 (HALF 1) of B for 32 columns of K and 64 columns of the product
template <int HALF>
__device__ __forceinline__ void copy_b32(u8* to, const u8* __restrict__ rhs, long long k32, int nt32, int n_tiles, int tid, bool full_n) {
  if (full_n) {
    #pragma unroll
    for (int b = 0; b < 2; ++b) {
      const u8* from = rhs + (k32 * n_tiles + nt32 + b) * 8192LL + HALF * 4096;
      #pragma unroll
      for (int step = 0; step < 2; ++step) {
        const int i = tid + step * 128;
        const int limb = i >> 6;
        const int off = (i & 63) << 4;
        cp_async_16b_uncond(to + limb * 2048 + b * 1024 + off, from + (i << 4));
      }
    }
  } else {
    #pragma unroll
    for (int b = 0; b < 2; ++b) {
      const int brick = nt32 + b;
      const bool valid = (brick < n_tiles);
      const u8* from = rhs + (k32 * n_tiles + (valid ? brick : 0)) * 8192LL + HALF * 4096;
      #pragma unroll
      for (int step = 0; step < 2; ++step) {
        const int i = tid + step * 128;
        const int limb = i >> 6;
        const int off = (i & 63) << 4;
        cp_async_16b(to + limb * 2048 + b * 1024 + off, from + (i << 4), valid);
      }
    }
  }
}
template <int HALF>
__device__ __forceinline__ void copy_b64(u8* to, const u8* __restrict__ rhs, long long k32, int nt32, int n_tiles, int tid, bool full_n) {
  copy_b32<HALF>(to, rhs, k32, nt32, n_tiles, tid, full_n);
  copy_b32<HALF>(to + 8192, rhs, k32 + 1, nt32, n_tiles, tid, full_n);
}

// 3 x 3 filters
template <int NT, int CI, int HW, int STRIDE>
__global__ void LIMB_LAUNCH_BOUNDS(128, 3)
wgrad_limb_kernel(const int64_t* __restrict__ x, const uint8_t* __restrict__ rhs, int64_t* __restrict__ products,
                  int n, int M, int M2, int Cout2, int n_tiles, long long K, long long kslice) {
  using S = Memory<NT, HW, STRIDE>;
  constexpr int HALF32 = NT * 128, HALF64 = NT * 256;
  extern __shared__ __align__(256) u8 smem[];
  u64* const ring = reinterpret_cast<u64*>(smem + S::B_BYTES);
  const int tid = threadIdx.x;

  const long long k_start = static_cast<long long>(blockIdx.z) * kslice;
  const long long k_end = (k_start + kslice < K) ? (k_start + kslice) : K;
  const u32 first = static_cast<u32>(k_start >> 6);
  const u32 tiles = (k_start < k_end) ? static_cast<u32>((k_end - k_start + 63) >> 6) : 0u;

  u32 channels, meta0, meta1;
  {
    const int m0 = static_cast<int>(blockIdx.x) * 64;
    int sh0, c0, sh1, c1;
    bool two;
    nhwc_ring_compute_chunks<CI>(m0, M, M2, sh0, c0, sh1, c1, two);
    channels = static_cast<u32>(sh0) | (static_cast<u32>(c0) << 1) | (static_cast<u32>(sh1) << 8) | (static_cast<u32>(c1) << 9) | (static_cast<u32>(two ? 1u : 0u) << 16);
    const int row = m0 + ((tid >> 5) << 4) + ((tid & 31) >> 2);
    meta0 = nhwc_ring_encode_row(row, M, M2, sh0, c0, c1);
    meta1 = nhwc_ring_encode_row(row + 8, M, M2, sh0, c0, c1);
  }
  const int nt32 = static_cast<int>(blockIdx.y) * (NT / 32);
  const bool full_n = (nt32 + (NT / 32) <= n_tiles);
  auto copy_x = [&](u32 tile, bool all) {
    copy_image_rows<CI, HW, STRIDE>(static_cast<u32>(__cvta_generic_to_shared(ring)), tile, all, x, n, static_cast<int>(channels & 1u), static_cast<int>((channels >> 1) & 127u),
                                    static_cast<int>((channels >> 8) & 1u), static_cast<int>((channels >> 9) & 127u), ((channels >> 16) & 1u) != 0u, tid);
  };

  if (tiles > 0u) {
    const long long k32 = static_cast<long long>(first) << 1;
    if constexpr (NT == 32) {
      copy_b_stage_32(smem, rhs, k32, nt32, n_tiles, tid);
      copy_b_stage_32(smem + 8192, rhs, k32 + 1, nt32, n_tiles, tid);
    } else {
      copy_b64<0>(smem, rhs, k32, nt32, n_tiles, tid, full_n);
      copy_b64<1>(smem + S::B_BYTES - HALF64, rhs, k32, nt32, n_tiles, tid, full_n);
    }
    copy_x(first, true);
    cp_async_commit();
  }

  u32 lo[NT / 2], hi[NT / 2];
  init_accumulators(lo, hi);

  if (tiles > 0u) {
    if constexpr (NT == 32) {
      u32 a0[4][4], a1[4][4];
      u32 h0[4][4], h1[4][4];
      cp_async_wait<0>();
      __syncthreads();
      load_a<HW, STRIDE>(ring, meta0, meta1, static_cast<int>(first >> S::LOG2_TILES), static_cast<int>((first & (S::TILES - 1)) << 1), tid, 0, a0, a1);
      for (u32 t = 0u; t < tiles; ++t) {
        const u32 s0 = (t & 1u) << 1;
        const u32 s1 = s0 | 1u;
        const u32 tile = first + t;
        const int img = static_cast<int>(tile >> S::LOG2_TILES);
        const int half = static_cast<int>((tile & (S::TILES - 1)) << 1);
        const uint64_t b0 = make_desc_sw32(smem + static_cast<size_t>(s0) * 8192);
        const uint64_t b1 = make_desc_sw32(smem + static_cast<size_t>(s1) * 8192);

        fence_a(a0, a1);
        wg_arrive();
        #pragma unroll
        for (int i = 0; i < 4; ++i) limb_times_b<NT>(lo, hi, i, 8 - i, a0[i], a1[i], b0, b1);
        wg_commit();

        if (t > 0u) wg_wait<1>();
        if (t + 1u < tiles) {
          const u32 next = s0 ^ 2u;
          const long long k32 = static_cast<long long>(tile + 1u) << 1;
          copy_b_stage_32(smem + static_cast<size_t>(next) * 8192, rhs, k32, nt32, n_tiles, tid);
          copy_b_stage_32(smem + static_cast<size_t>(next | 1) * 8192, rhs, k32 + 1, nt32, n_tiles, tid);
          copy_x(tile, false);
          cp_async_commit();
        }
        load_a<HW, STRIDE>(ring, meta0, meta1, img, half, tid, 1, h0, h1);
        fence_a(h0, h1);
        wg_arrive();
        #pragma unroll
        for (int i = 0; i < 4; ++i) limb_times_b<NT>(lo, hi, 4 + i, 4 - i, h0[i], h1[i], b0, b1);
        wg_commit();

        if (t + 1u < tiles) {
          cp_async_wait<0>();
          __syncthreads();
          wg_wait<1>();
          const u32 next = tile + 1u;
          load_a<HW, STRIDE>(ring, meta0, meta1, static_cast<int>(next >> S::LOG2_TILES), static_cast<int>((next & (S::TILES - 1)) << 1), tid, 0, a0, a1);
        }
        #pragma unroll
        for (int r = 0; r < NT / 2; ++r) keep(hi[r]);
      }
      wg_wait<0>();
      cp_async_wait<0>();
    } else if constexpr (STRIDE == 1) {
      for (u32 t = 0u; t < tiles; ++t) {
        cp_async_wait<0>();
        fence_async(!full_n);
        __syncthreads();

        const u32 cur = t & 1u;
        u8* const b_cur = smem + static_cast<size_t>(cur) * HALF64;
        u8* const b_next = smem + static_cast<size_t>(cur ^ 1u) * HALF64;
        const u32 tile = first + t;
        const int img = static_cast<int>(tile >> S::LOG2_TILES);
        const int half = static_cast<int>((tile & (S::TILES - 1)) << 1);

        u32 a0[4][4];
        u32 a1[4][4];
        load_a<HW, STRIDE>(ring, meta0, meta1, img, half, tid, 0, a0, a1);
        fence_a(a0, a1);
        wg_arrive();
        {
          const uint64_t lo0 = make_desc_sw32(b_cur);
          const uint64_t lo1 = make_desc_sw32(b_cur + HALF32);
          const uint64_t hi0 = make_desc_sw32(smem + 2 * HALF64);
          const uint64_t hi1 = make_desc_sw32(smem + 2 * HALF64 + HALF32);
          #pragma unroll
          for (int i = 0; i < 4; ++i) {
            limb_times_b<NT>(lo, hi, i, 4, a0[i], a1[i], lo0, lo1);
            limb_times_b<NT>(lo, hi, i + 4, 4 - i, a0[i], a1[i], hi0, hi1);
          }
        }
        wg_commit();

        if (t + 1u < tiles) {
          const long long k32 = static_cast<long long>(tile + 1u) << 1;
          copy_b64<0>(b_next, rhs, k32, nt32, n_tiles, tid, full_n);
          cp_async_commit();
        }
        wg_wait<0>();

        load_a<HW, STRIDE>(ring, meta0, meta1, img, half, tid, 1, a0, a1);
        if (t + 1u < tiles) {
          __syncthreads();
          const long long k32 = static_cast<long long>(tile + 1u) << 1;
          copy_b64<1>(smem + 2 * HALF64, rhs, k32, nt32, n_tiles, tid, full_n);
          copy_x(tile, false);
          cp_async_commit();
        }
        fence_a(a0, a1);
        wg_arrive();
        {
          const uint64_t lo0 = make_desc_sw32(b_cur);
          const uint64_t lo1 = make_desc_sw32(b_cur + HALF32);
          #pragma unroll
          for (int i = 0; i < 4; ++i) limb_times_b<NT>(lo, hi, 4 + i, 4 - i, a0[i], a1[i], lo0, lo1);
        }
        wg_commit();
        #pragma unroll
        for (int r = 0; r < NT / 2; ++r) keep(hi[r]);
        wg_wait<0>();
      }
      cp_async_wait<0>();
    } else {
      const u32 meta = meta0 | (meta1 << 16);
      cp_async_wait<0>();
      fence_async(!full_n);
      __syncthreads();
      for (u32 t = 0u; t < tiles; ++t) {
        const u32 tile = first + t;
        const int img = static_cast<int>(tile >> S::LOG2_TILES);
        const int half = static_cast<int>((tile & (S::TILES - 1)) << 1);
        u32 a0[4][4];
        u32 a1[4][4];
        load_a<HW, STRIDE>(ring, meta, img, half, tid, 0, a0);
        load_a<HW, STRIDE>(ring, meta, img, half + 1, tid, 0, a1);
        fence_a(a0, a1);

        // Limbs 4-7 of B while limbs 0-3 of this tile are still copied
        wg_arrive();
        {
          const uint64_t hi0 = make_desc_sw32(smem + HALF64);
          const uint64_t hi1 = make_desc_sw32(smem + HALF64 + HALF32);
          #pragma unroll
          for (int i = 0; i < 4; ++i) limb_times_b<NT>(lo, hi, i + 4, 4 - i, a0[i], a1[i], hi0, hi1);
        }
        wg_commit();
        if (t > 0u) {
          cp_async_wait<0>();
          fence_async(!full_n);
          __syncthreads();
        }
        wg_arrive();
        {
          const uint64_t lo0 = make_desc_sw32(smem);
          const uint64_t lo1 = make_desc_sw32(smem + HALF32);
          #pragma unroll
          for (int i = 0; i < 4; ++i) limb_times_b<NT>(lo, hi, i, 4, a0[i], a1[i], lo0, lo1);
        }
        wg_commit();
        wg_wait<0>();

        load_a<HW, STRIDE>(ring, meta, img, half, tid, 1, a0);
        load_a<HW, STRIDE>(ring, meta, img, half + 1, tid, 1, a1);
        if (t + 1u < tiles) {
          __syncthreads();
          const long long k32 = static_cast<long long>(tile + 1u) << 1;
          copy_b64<1>(smem + HALF64, rhs, k32, nt32, n_tiles, tid, full_n);
          copy_x(tile, false);
          cp_async_commit();
        }
        fence_a(a0, a1);
        wg_arrive();
        {
          const uint64_t lo0 = make_desc_sw32(smem);
          const uint64_t lo1 = make_desc_sw32(smem + HALF32);
          #pragma unroll
          for (int i = 0; i < 4; ++i) limb_times_b<NT>(lo, hi, 4 + i, 4 - i, a0[i], a1[i], lo0, lo1);
        }
        wg_commit();
        #pragma unroll
        for (int r = 0; r < NT / 2; ++r) keep(hi[r]);
        wg_wait<0>();

        if (t + 1u < tiles) {
          cp_async_wait<0>();
          fence_async(!full_n);
          __syncthreads();
          const long long k32 = static_cast<long long>(tile + 1u) << 1;
          copy_b64<0>(smem, rhs, k32, nt32, n_tiles, tid, full_n);
          cp_async_commit();
        }
      }
    }
  }
  fence_regs(lo);
  const int m0 = static_cast<int>(blockIdx.x) * 64;
  const int n0 = static_cast<int>(blockIdx.y) * NT;
  int64_t* out = products + static_cast<long long>(blockIdx.z) * M2 * Cout2;
  #pragma unroll
  for (int r = 0; r < NT / 2; ++r) {
    int row, col;
    clayout_coord(tid, r, row, col);
    const int gr = m0 + row;
    const int gc = n0 + col;
    if (gr < M2 && gc < Cout2) {
      const u64 val = (static_cast<u64>(hi[r]) << 32) | static_cast<u64>(lo[r]);
      out[static_cast<long long>(gr) * Cout2 + gc] = static_cast<int64_t>(val);
    }
  }
}

// The same for 64 channels of 8 x 8 pixels: the descriptions of the rows are kept in shared memory
__device__ __forceinline__ u32 load_word(u32 smem_addr) {
  u32 v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(smem_addr));
  return v;
}
__device__ __forceinline__ void store_word(u32 smem_addr, u32 v) {
  asm volatile("st.shared.u32 [%0], %1;" :: "r"(smem_addr), "r"(v) : "memory");
}
__device__ __forceinline__ void store_output(int64_t* to, u32 lo, u32 hi) {
  asm volatile(
      "{\n\t"
      ".reg .b64 val64;\n\t"
      "mov.b64 val64, {%1, %2};\n\t"
      "st.global.u64 [%0], val64;\n\t"
      "}"
      :: "l"(to), "r"(lo), "r"(hi) : "memory");
}

__global__ void LIMB_LAUNCH_BOUNDS(128, 3)
wgrad_limb_8x8_kernel(const int64_t* __restrict__ x, const uint8_t* __restrict__ rhs, int64_t* __restrict__ products,
                      int n, int M, int M2, int Cout2, int n_tiles, long long K, long long kslice) {
  constexpr int NT = 64, CI = 64, HW = 8, HALF32 = NT * 128, HALF64 = NT * 256;
  using S = Memory<NT, HW, 1>;
  constexpr u32 ROWS = S::BYTES, PART = ROWS + 128u;
  extern __shared__ __align__(256) u8 smem[];
  const u32 base = static_cast<u32>(__cvta_generic_to_shared(smem));
  const int tid = threadIdx.x;
  {
    const int m0 = static_cast<int>(blockIdx.x) * 64;
    int sh0, c0, sh1, c1;
    bool two;
    nhwc_ring_compute_chunks<CI>(m0, M, M2, sh0, c0, sh1, c1, two);
    if (tid == 0) {
      const long long k_start = static_cast<long long>(blockIdx.z) * kslice;
      const long long k_end = (k_start + kslice < K) ? (k_start + kslice) : K;
      store_word(base + PART + 0u, static_cast<u32>(k_start >> 6));
      store_word(base + PART + 4u, (k_start < k_end) ? static_cast<u32>((k_end - k_start + 63) >> 6) : 0u);
      store_word(base + PART + 8u, static_cast<u32>(sh0) | (static_cast<u32>(c0) << 1) | (static_cast<u32>(sh1) << 8) | (static_cast<u32>(c1) << 9) | (static_cast<u32>(two ? 1u : 0u) << 16));
    }
    if ((tid & 3) == 0) {
      const int row = m0 + ((tid >> 5) << 4) + ((tid & 31) >> 2);
      const u32 meta0 = nhwc_ring_encode_row(row, M, M2, sh0, c0, c1);
      const u32 meta1 = nhwc_ring_encode_row(row + 8, M, M2, sh0, c0, c1);
      store_word(base + ROWS + static_cast<u32>((tid >> 2) << 2), meta0 | (meta1 << 16));
    }
  }
  __syncthreads();

  u32 lo[NT / 2], hi[NT / 2];
  const u32 first = load_word(base + PART + 0u);
  const u32 tiles = load_word(base + PART + 4u);
  const u64* const ring = reinterpret_cast<const u64*>(smem + S::B_BYTES);
  auto copy_x = [&](u32 tile, bool all) {
    const u32 channels = *reinterpret_cast<const u32*>(smem + PART + 8u);
    copy_image_rows<CI, HW, 1>(base + S::B_BYTES, tile, all, x, n, static_cast<int>(channels & 1u), static_cast<int>((channels >> 1) & 127u),
                                    static_cast<int>((channels >> 8) & 1u), static_cast<int>((channels >> 9) & 127u), ((channels >> 16) & 1u) != 0u, tid);
  };
  if (tiles > 0u) {
    const int nt32 = static_cast<int>(blockIdx.y) * (NT / 32);
    const long long k32 = static_cast<long long>(first) << 1;
    const bool full_n = (nt32 + (NT / 32) <= n_tiles);
    copy_b64<0>(smem, rhs, k32, nt32, n_tiles, tid, full_n);
    copy_b64<1>(smem + 2 * HALF64, rhs, k32, nt32, n_tiles, tid, full_n);
    copy_x(first, true);
    cp_async_commit();
  }
  __syncthreads();
  init_accumulators(lo, hi);

  if (tiles != 0u) {
    const int nt32 = static_cast<int>(blockIdx.y) * (NT / 32);
    const bool full_n = (nt32 + (NT / 32) <= n_tiles);
    const u32 meta = reinterpret_cast<const u32*>(smem + ROWS)[tid >> 2];
    for (u32 t = 0u; t < tiles; ++t) {
      cp_async_wait<0>();
      fence_async(!full_n);
      __syncthreads();

      const u32 cur = t & 1u;
      u8* const b_cur = smem + static_cast<size_t>(cur) * HALF64;
      u8* const b_next = smem + static_cast<size_t>(cur ^ 1u) * HALF64;
      const u32 tile = first + t;
      const int img = static_cast<int>(tile >> S::LOG2_TILES);
      const int half = static_cast<int>((tile & (S::TILES - 1)) << 1);

      u32 a0[4][4];
      u32 a1[4][4];
      load_a<HW, 1>(ring, meta, img, half, tid, 0, a0);
      load_a<HW, 1>(ring, meta, img, half + 1, tid, 0, a1);
      fence_a(a0, a1);
      wg_arrive();
      {
        uint64_t b0 = make_desc_sw32(b_cur);
        uint64_t b1 = make_desc_sw32(b_cur + HALF32);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          #pragma unroll
          for (int i = 0; i < 4; ++i) mma64_rs<NT, false>(lo, hi, i + j, a0[i], a1[i], b0, b1);
          b0 = desc_add_bytes(b0, NT * 32);
          b1 = desc_add_bytes(b1, NT * 32);
        }
        b0 = make_desc_sw32(smem + 2 * HALF64);
        b1 = make_desc_sw32(smem + 2 * HALF64 + HALF32);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          #pragma unroll
          for (int i = 0; i < 4 - j; ++i) mma64_rs<NT, false>(lo, hi, i + j + 4, a0[i], a1[i], b0, b1);
          b0 = desc_add_bytes(b0, NT * 32);
          b1 = desc_add_bytes(b1, NT * 32);
        }
      }
      wg_commit();

      if (t + 1u < tiles) {
        const long long k32 = static_cast<long long>(tile + 1u) << 1;
        copy_b64<0>(b_next, rhs, k32, nt32, n_tiles, tid, full_n);
        copy_x(tile, false);
        cp_async_commit();
      }
      wg_wait<0>();

      load_a<HW, 1>(ring, meta, img, half, tid, 1, a0);
      load_a<HW, 1>(ring, meta, img, half + 1, tid, 1, a1);
      if (t + 1u < tiles) {
        __syncthreads();
        const long long k32 = static_cast<long long>(tile + 1u) << 1;
        copy_b64<1>(smem + 2 * HALF64, rhs, k32, nt32, n_tiles, tid, full_n);
        cp_async_commit();
      }
      fence_a(a0, a1);
      wg_arrive();
      {
        uint64_t b0 = make_desc_sw32(b_cur);
        uint64_t b1 = make_desc_sw32(b_cur + HALF32);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          #pragma unroll
          for (int i = 0; i < 4 - j; ++i) mma64_rs<NT, false>(lo, hi, 4 + i + j, a0[i], a1[i], b0, b1);
          b0 = desc_add_bytes(b0, NT * 32);
          b1 = desc_add_bytes(b1, NT * 32);
        }
      }
      wg_commit();
      #pragma unroll
      for (int r = 0; r < NT / 2; ++r) keep(hi[r]);
      wg_wait<0>();
    }
    cp_async_wait<0>();
  }

  fence_regs(lo);
  const int m0 = static_cast<int>(blockIdx.x) * 64;
  const int n0 = static_cast<int>(blockIdx.y) * NT;
  int64_t* out = products + static_cast<long long>(blockIdx.z) * M2 * Cout2;
  const int row0 = m0 + ((tid >> 5) << 4) + ((tid & 31) >> 2), row1 = row0 + 8;
  const int col = n0 + ((tid & 3) << 1);
  #pragma unroll
  for (int c = 0; c < NT / 8; ++c) {
    const int gc = col + (c << 3);
    const int r = c << 2;
    if (row0 < M2) {
      if (gc < Cout2) store_output(out + static_cast<long long>(row0) * Cout2 + gc, lo[r + 0], hi[r + 0]);
      if (gc + 1 < Cout2) store_output(out + static_cast<long long>(row0) * Cout2 + gc + 1, lo[r + 1], hi[r + 1]);
    }
    if (row1 < M2) {
      if (gc < Cout2) store_output(out + static_cast<long long>(row1) * Cout2 + gc, lo[r + 2], hi[r + 2]);
      if (gc + 1 < Cout2) store_output(out + static_cast<long long>(row1) * Cout2 + gc + 1, lo[r + 3], hi[r + 3]);
    }
    __syncwarp();
  }
}

// First layer (3 input channels): A comes directly from the images. Shared memory: 4 tiles of B with 32 columns of K, limbs 4-7 of A of each thread, 64 RowMeta
constexpr int FIRST_B = 4 * 8192, FIRST_A = 16384, FIRST_BYTES = FIRST_B + FIRST_A + 64 * sizeof(RowMeta);

__device__ __forceinline__ void copy_b_or_zero(u8* to, const u8* __restrict__ rhs, long long k32, long long k_tiles, int nt32, int n_tiles, int tid) {
  if (k32 < k_tiles) {
    copy_b_stage_32(to, rhs, k32, nt32, n_tiles, tid);
  } else {
    uint4* to16 = reinterpret_cast<uint4*>(to);
    #pragma unroll
    for (int step = 0; step < 4; ++step) to16[tid + step * 128] = make_uint4(0u, 0u, 0u, 0u);
  }
}

// Four elements of one row of A from p on, step_w apart: limbs 0-3 to a, limbs 4-7 to the part sA of shared memory. Elements outside of the image are 0.
__device__ __forceinline__ void load_elements(const int64_t* p, long long step_w, bool h_ok, int rem, int w, int sw, int W, u32 (&a)[4][4], u32* sA, int slot, int tid) {
  u64 v[4];
  #pragma unroll
  for (int q = 0; q < 4; ++q) v[q] = ldg_u64_pred(p + q * step_w, h_ok && (q < rem) && (static_cast<unsigned>(w + q * sw) < static_cast<unsigned>(W)));
  split_words(static_cast<u32>(v[0]), static_cast<u32>(v[1]), static_cast<u32>(v[2]), static_cast<u32>(v[3]), [&](int l, u32 limb) { a[l][slot] = limb; });
  split_words(static_cast<u32>(v[0] >> 32), static_cast<u32>(v[1] >> 32), static_cast<u32>(v[2] >> 32), static_cast<u32>(v[3] >> 32),
              [&](int l, u32 limb) { sA[((l * 4 + slot) << 7) + tid] = limb; });
}

// Elements k ... k + 3 of two rows of A
__device__ __forceinline__ void load_images(u32 (&a)[4][4], u32* sA, int slot, int tid, const RowMeta* rows, int row0, int row1, long long k, long long k_end, const FastDivMod& div_L, const FastDivMod& div_OW,
                                            int H, int W, int sh, int sw, long long xsn, long long xsh, long long xsw, long long step_w) {
  const int rem = (k + 4 <= k_end) ? 4 : ((k < k_end) ? static_cast<int>(k_end - k) : 0);
  uint32_t i0 = 0, l0 = 0, oh0 = 0, ow0 = 0;
  if (rem > 0) {
    div_L.divmod(static_cast<uint32_t>(k), i0, l0);
    div_OW.divmod(l0, oh0, ow0);
  }
  const int oh = static_cast<int>(oh0) * sh;
  const int ow = static_cast<int>(ow0) * sw;
  const long long koff = static_cast<long long>(i0) * xsn + static_cast<long long>(oh) * xsh + static_cast<long long>(ow) * xsw;
  {
    const RowMeta rm = rows[row0];
    const bool h_ok = (rem > 0) && (static_cast<unsigned>(oh + rm.kh_m_ph) < static_cast<unsigned>(H));
    load_elements(rm.ptr + koff, step_w, h_ok, rem, ow + rm.kw_m_pw, sw, W, a, sA, slot, tid);
  }
  __syncwarp();
  {
    const RowMeta rm = rows[row1];
    const bool h_ok = (rem > 0) && (static_cast<unsigned>(oh + rm.kh_m_ph) < static_cast<unsigned>(H));
    load_elements(rm.ptr + koff, step_w, h_ok, rem, ow + rm.kw_m_pw, sw, W, a, sA, slot + 1, tid);
  }
  __syncwarp();
}

__global__ void LIMB_LAUNCH_BOUNDS(128, 4)
wgrad_limb_first_layer_kernel(const int64_t* __restrict__ x, const uint8_t* __restrict__ rhs, int64_t* __restrict__ products,
                              int n, int CI, int H, int W, int KH, int KW, int ph, int pw, int sh, int sw, int M, int M2, int Cout2, int n_tiles,
                              long long K, long long kslice, FastDivMod div_L, FastDivMod div_OW, long long xsn, long long xsc, long long xsh, long long xsw) {
  constexpr int NT = 32;
  extern __shared__ __align__(256) u8 smem[];
  u32* const sA0 = reinterpret_cast<u32*>(smem + FIRST_B);
  u32* const sA1 = sA0 + 2048;
  RowMeta* const rows = reinterpret_cast<RowMeta*>(smem + FIRST_B + FIRST_A);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int m0 = static_cast<int>(blockIdx.x) * 64;
  const int nt32 = static_cast<int>(blockIdx.y);
  const int n0 = nt32 * NT;
  const int part = static_cast<int>(blockIdx.z);

  const long long k_start = static_cast<long long>(part) * kslice;
  const long long k_end = (k_start + kslice < K) ? (k_start + kslice) : K;
  const long long first = k_start >> 5;
  const long long k_tiles = (K + 31) >> 5;
  const int tiles = (k_start < k_end) ? static_cast<int>((k_end - k_start + 63) >> 6) : 0;

  if (tid < 64) rows[tid] = make_row_meta(x, m0 + tid, M, M2, n, KH, KW, ph, pw, xsn, xsc, xsh, xsw);
  if (tiles > 0) {
    copy_b_or_zero(smem, rhs, first, k_tiles, nt32, n_tiles, tid);
    copy_b_or_zero(smem + 8192, rhs, first + 1, k_tiles, nt32, n_tiles, tid);
    cp_async_commit();
  }
  __syncthreads();

  u32 lo[NT / 2], hi[NT / 2];
  init_accumulators(lo, hi);

  if (tiles > 0) {
    const int row0 = (warp << 4) + g;
    const int row1 = row0 + 8;
    const long long step_w = static_cast<long long>(sw) * xsw;

    for (int t = 0; t < tiles; ++t) {
      const long long kt0 = first + (static_cast<long long>(t) << 1);
      const long long kt1 = kt0 + 1;
      const int s0 = (t & 1) << 1;
      const int s1 = s0 | 1;

      u32 a0[4][4];
      u32 a1[4][4];
      const long long k0 = (kt0 << 5) + (t4 << 2);
      load_images(a0, sA0, 0, tid, rows, row0, row1, k0, k_end, div_L, div_OW, H, W, sh, sw, xsn, xsh, xsw, step_w);
      load_images(a0, sA0, 2, tid, rows, row0, row1, k0 + 16, k_end, div_L, div_OW, H, W, sh, sw, xsn, xsh, xsw, step_w);
      const long long k1 = (kt1 << 5) + (t4 << 2);
      load_images(a1, sA1, 0, tid, rows, row0, row1, k1, k_end, div_L, div_OW, H, W, sh, sw, xsn, xsh, xsw, step_w);
      load_images(a1, sA1, 2, tid, rows, row0, row1, k1 + 16, k_end, div_L, div_OW, H, W, sh, sw, xsn, xsh, xsw, step_w);

      cp_async_wait<0>();
      fence_async(kt1 >= k_tiles);
      __syncthreads();

      const uint64_t b0 = make_desc_sw32(smem + static_cast<size_t>(s0) * 8192);
      const uint64_t b1 = make_desc_sw32(smem + static_cast<size_t>(s1) * 8192);
      fence_a(a0, a1);
      wg_arrive();
      #pragma unroll
      for (int i = 0; i < 4; ++i) limb_times_b<NT>(lo, hi, i, 8 - i, a0[i], a1[i], b0, b1);
      wg_commit();

      if (t + 1 < tiles) {
        const int next = s0 ^ 2;
        copy_b_or_zero(smem + static_cast<size_t>(next) * 8192, rhs, kt0 + 2, k_tiles, nt32, n_tiles, tid);
        copy_b_or_zero(smem + static_cast<size_t>(next | 1) * 8192, rhs, kt0 + 3, k_tiles, nt32, n_tiles, tid);
        cp_async_commit();
      }
      wg_wait<0>();

      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
          a0[i][s] = sA0[((i * 4 + s) << 7) + tid];
          a1[i][s] = sA1[((i * 4 + s) << 7) + tid];
        }
        fence_rA(a0[i]);
        fence_rA(a1[i]);
      }
      wg_arrive();
      #pragma unroll
      for (int i = 0; i < 4; ++i) limb_times_b<NT>(lo, hi, 4 + i, 4 - i, a0[i], a1[i], b0, b1);
      wg_commit();
      #pragma unroll
      for (int r = 0; r < NT / 2; ++r) keep(hi[r]);
      wg_wait<0>();
    }
    cp_async_wait<0>();
  }
  fence_regs(lo);
  int64_t* out = products + static_cast<long long>(part) * M2 * Cout2;
  #pragma unroll
  for (int r = 0; r < NT / 2; ++r) {
    int row, col;
    clayout_coord(tid, r, row, col);
    const int gr = m0 + row;
    const int gc = n0 + col;
    if (gr < M2 && gc < Cout2) {
      const u64 val = (static_cast<u64>(hi[r]) << 32) | static_cast<u64>(lo[r]);
      out[static_cast<long long>(gr) * Cout2 + gc] = static_cast<int64_t>(val);
    }
  }
}

constexpr int BATCH = 128;

// parts: of K in the kernel with limb accumulation; 0: the software kernel is faster
struct Layer {
  int CI, HW, filter, stride, CO, calls, parts;
  int OW() const { return HW / stride; }
  int M2() const { return 2 * CI * filter * filter; }
  long long K() const { return static_cast<long long>(BATCH) * OW() * OW(); }
};

void launch_software(const Layer& l, int parts, const int64_t* x, const uint8_t* rhs, int64_t* products) {
  const int pad = l.filter / 2;
  wgrad_tc_wgmma_launch(x, rhs, products, BATCH, l.CI, l.HW, l.HW, l.filter, l.filter, l.OW(), l.OW(), pad, pad, l.stride, l.stride, 2 * l.CO, parts,
                        static_cast<long long>(l.HW) * l.HW * l.CI, 1, static_cast<long long>(l.HW) * l.CI, l.CI, 0);
}

template <class Kernel, class... Args>
void launch(Kernel kernel, const Layer& l, int NT, int smem, Args... args) {
  check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  kernel<<<dim3((l.M2() + 63) / 64, (2 * l.CO + NT - 1) / NT, l.parts), 128, smem>>>(args...);
}

void launch_limb(const Layer& l, const int64_t* x, const uint8_t* rhs, int64_t* products) {
  const int M2 = l.M2(), M = M2 / 2, Cout2 = 2 * l.CO, n_tiles = (Cout2 + 31) / 32;
  const long long K = l.K(), kslice = ((K / 64 + l.parts - 1) / l.parts) * 64;
  const auto run = [&](auto kernel, int NT, int smem) { launch(kernel, l, NT, smem, x, rhs, products, BATCH, M, M2, Cout2, n_tiles, K, kslice); };
  if (l.CI == 3) {
    launch(wgrad_limb_first_layer_kernel, l, 32, FIRST_BYTES, x, rhs, products, BATCH, l.CI, l.HW, l.HW, 3, 3, 1, 1, l.stride, l.stride, M, M2, Cout2, n_tiles, K, kslice,
           FastDivMod::make(l.OW() * l.OW()), FastDivMod::make(l.OW()), static_cast<long long>(l.HW) * l.HW * l.CI, 1LL, static_cast<long long>(l.HW) * l.CI, static_cast<long long>(l.CI));
  } else if (l.HW == 8) run(wgrad_limb_8x8_kernel, 64, Memory<64, 8, 1>::BYTES + 128 + 16);
  else if (l.HW == 32 && l.stride == 1) run(wgrad_limb_kernel<32, 16, 32, 1>, 32, Memory<32, 32, 1>::BYTES);
  else if (l.HW == 16 && l.stride == 1) run(wgrad_limb_kernel<64, 32, 16, 1>, 64, Memory<64, 16, 1>::BYTES);
  else if (l.HW == 32) run(wgrad_limb_kernel<64, 16, 32, 2>, 64, Memory<64, 32, 2>::BYTES);
  else run(wgrad_limb_kernel<64, 32, 16, 2>, 64, Memory<64, 16, 2>::BYTES);
}

// Median time of 25 launches after 5 that do not count. The 80 MB written before each of them replace the contents of the L2 cache.
constexpr size_t OTHER_BYTES = 80 << 20;
double time_cold(const std::function<void()>& launch, uint8_t* other) {
  std::vector<double> us;
  for (int r = -5; r < 25; ++r) {
    if (r == 0) check(cudaDeviceSynchronize());
    check(cudaMemsetAsync(other, r & 0xFF, OTHER_BYTES));
    if (r < 0) launch(); else us.push_back(time_us(launch));
  }
  std::sort(us.begin(), us.end());
  return us[us.size() / 2];
}

std::vector<u64> sum_of_parts(const int64_t* products, int parts, long long n) {
  std::vector<u64> all(parts * n), sum(n);
  check(cudaMemcpy(all.data(), products, all.size() * sizeof(u64), cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < all.size(); ++i) sum[i % n] += all[i];
  return sum;
}

void run(const Layer& l, uint8_t* other) {
  const long long pixels = static_cast<long long>(BATCH) * l.CI * l.HW * l.HW, n = static_cast<long long>(l.M2()) * 2 * l.CO, bytes = wgrad_rhs_u8_bytes(l.K(), l.CO);
  const int parts = wgrad_tc_choose_splits(l.M2(), 2 * l.CO, l.K());
  Buffer<int64_t> x(2 * pixels), rhs(bytes / 8), products(std::max(parts, l.parts) * n);
  shares(x, pixels, 1); shares(rhs, bytes / 16, 2);
  const uint8_t* rhs_u8 = reinterpret_cast<const uint8_t*>(static_cast<int64_t*>(rhs));
  const auto software = [&] { launch_software(l, parts, x, rhs_u8, products); };
  const auto limb = [&] { launch_limb(l, x, rhs_u8, products); };
  if (EXACT) {
    if (!l.parts) return;
    software(); const auto expected = sum_of_parts(products, parts, n);
    limb(); const auto got = sum_of_parts(products, l.parts, n);
    long long wrong = 0;
    for (long long i = 0; i < n; ++i) wrong += expected[i] != got[i];
    printf("%d x %d, K = %lld: %lld of %lld outputs differ\n", l.M2(), 2 * l.CO, l.K(), wrong, n);
    return;
  }
  double s = 0, t = 0;
  for (int round = 0; round < 2; ++round) {
    s += time_cold(software, other) / 2;
    if (l.parts) t += time_cold(limb, other) / 2;
  }
  printf("%d,%d,%lld,%d,%d,%d,%.2f,%.2f\n", l.M2(), 2 * l.CO, l.K(), l.calls, parts, l.parts ? l.parts : parts, s, l.parts ? t : s);
}

// Sum of the parts of the first shape, without truncation as in the training. Only the differences between the rows are used.
void run_sum() {
  const int parts[4] = {103, 206, 256, 309}, M = 144, CO = 16;
  Buffer<int64_t> products(309LL * 2 * M * 2 * CO), out(2LL * M * CO);
  shares(products, 309LL * 2 * M * CO, 3);
  maskedml_knob_set("MASKEDML_MASK_RNG", "chacha20");
  double us[4] = {};
  for (int round = 0; round < 2; ++round)
    for (int i = 0; i < 4; ++i) {
      const int j = round ? 3 - i : i;
      us[j] += median_us({[&] { wgrad_fin_launch(products, 12345, out, parts[j], M, CO, 0, 0, nullptr, 0, 0); }}, 20, 100)[0] / 2;
    }
  puts("\nrows,columns,parts,time");
  for (int i = 0; i < 4; ++i) printf("%d,%d,%d,%.2f\n", 2 * M, 2 * CO, parts[i], us[i]);
}
}  // namespace limb

int main() {
  using namespace limb;
  if (!EXACT) puts("rows,columns,K,calls,parts_software,parts_latc,software,latc");
  Buffer<uint8_t> other(OTHER_BYTES);
  for (const Layer& l : std::vector<Layer>{{16, 32, 3, 1, 16, 6, 206}, {32, 16, 3, 1, 32, 5, 43}, {64, 8, 3, 1, 64, 5, 11}, {16, 32, 3, 2, 32, 1, 74}, {32, 16, 3, 2, 64, 1, 22},
                                           {3, 32, 3, 1, 16, 1, 512}, {16, 32, 1, 2, 32, 1, 0}, {32, 16, 1, 2, 64, 1, 0}}) run(l, other);
  if (!EXACT) run_sum();
}
