// Attention product PV of the LLM prefill, and QK^T for 128 tokens, which the same kernels compute: software kernel and kernel with 64-bit limb accumulation
#include "llm_sw_pv_kouter.cu"
#include "limb_accumulation.cuh"

namespace limb {
using namespace llmsw;

// Four masks from the stream of the first output of the group
template <class RNG>
__device__ __forceinline__ void draw4(const MaskBlock<RNG>& block, u64 seed, u64 e, u64* a, u64* b, u64* c, u64* d) {
  RNG st;
  mask_init(&st, block, seed, e, 0);
  u64* s[4] = {a, b, c, d};
  #pragma unroll
  for (int i = 0; i < 4; ++i) { const u64 lo = curand(&st); const u64 hi = curand(&st); *s[i] = (hi << 32) | lo; }
}

// Tile of 64 x NT outputs. B lies in a ring of HS half stages in shared memory; a half stage holds 4 of the 8 limbs of 64 columns of K.
// NEXT_A: where the next 64 columns of A wait during the MMAs: 0 nowhere (loaded afterwards), 1 in 64 more registers,
//         2 in 32 more registers and in those of limbs 4 to 7, whose MMAs go first
template <int NT_, int HS_, int NEXT_A_, int BLOCKS_PER_SM_, int UNROLL_, bool STAGE_OUTPUTS_>
struct Form {
  static constexpr int NT = NT_, HS = HS_, NEXT_A = NEXT_A_, BLOCKS_PER_SM = BLOCKS_PER_SM_, UNROLL = UNROLL_;
  static constexpr bool STAGE_OUTPUTS = STAGE_OUTPUTS_;  // the accumulators move to shared memory before the masks are drawn
  static constexpr size_t HALF_STAGE = 8ULL * (NT / 32) * 1024, SMEM = HS * HALF_STAGE;
};
using Form32 = Form<32, 4, 0, 4, 4, true>;
using Form64 = Form<64, 4, 1, 2, 8, false>;
using Form128 = Form<128, 3, 2, 2, 2, false>;

// OP_MODE 0: product + s, 1: product - s, 2: added to the output. The parameters are those of the software kernel.
template <class RNG, class F, int OP_MODE, bool NSWIZ>
__global__ void LIMB_LAUNCH_BOUNDS(128, F::BLOCKS_PER_SM)
pv_limb_kernel(const int64_t* __restrict__ P_share, const int8_t* __restrict__ V_pack, int64_t* __restrict__ Z_out, const int64_t* __restrict__ starts,
               int G, int Gk, int yrep, int M, int K, int N, int causal, u64 seed_s, const int64_t* __restrict__ seedp, int seed_idx) {
  constexpr int NT = F::NT, NB = NT / 32, NREGS = NT / 2, HS = F::HS;
  constexpr bool MASKED = OP_MODE != 2;
  MaskBlock<RNG> mblk;
  u64 seed = seed_s;
  if constexpr (MASKED) { if (seedp) seed = static_cast<u64>(seedp[seed_idx]); }

  extern __shared__ uint8_t smem_dyn[];
  int8_t* sB_base = reinterpret_cast<int8_t*>(smem_dyn);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int cta_m = NSWIZ ? ((M >> 6) - 1 - static_cast<int>(blockIdx.y)) : static_cast<int>(blockIdx.x);
  const int nt = NSWIZ ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.y);
  const long long bi = static_cast<long long>(blockIdx.z);
  const long long hh = bi / G;
  const long long gq = bi - hh * G;
  const long long bj = hh * Gk + (gq / yrep);
  const int n0 = nt * NT, k_tiles = K >> 5, n_tiles_32 = N >> 5;

  // QK^T: zeros above the diagonal
  if (causal == 1) {
    const long long past = static_cast<long long>(N - M);
    bool dead = (static_cast<long long>(n0) >= past + static_cast<long long>(cta_m + 1) * 64);
    if (!dead && starts != nullptr) {
      long long lo = starts[bi];
      const long long bmin = past + static_cast<long long>(cta_m) * 64;
      if (lo > bmin) lo = bmin;
      if (lo < 0) lo = 0;
      lo &= ~(static_cast<long long>(NT) - 1);
      dead = (static_cast<long long>(n0 + NT) <= lo);
    }
    if (dead) {
      if constexpr (MASKED) {
        int64_t* z_base = Z_out + bi * static_cast<long long>(M) * N;
        #pragma unroll
        for (int e = tid; e < 64 * (NT >> 1); e += 128) {
          const int rr = e / (NT >> 1);
          const int cc = (e - rr * (NT >> 1)) << 1;
          *reinterpret_cast<ulonglong2*>(z_base + static_cast<long long>((cta_m << 6) + rr) * N + n0 + cc) = make_ulonglong2(0ULL, 0ULL);
        }
      }
      return;
    }
  }

  int ks_beg = 0, ks_end = K >> 6;  // steps of 64 columns
  if (causal == 2) {
    const long long sv = starts ? starts[bi] : 0LL;
    causal_pv_ktile_bounds(cta_m, M, K, 64, 64, sv, starts != nullptr, ks_beg, ks_end);
  }
  const int n_steps = ks_end - ks_beg;
  const int m_r0 = (cta_m << 6) + (warp << 4) + g, m_r1 = m_r0 + 8;
  const int64_t* p_base = P_share + bi * static_cast<long long>(M) * K;
  const int64_t* row0_ptr = p_base + static_cast<long long>(m_r0) * K;
  const int64_t* row1_ptr = p_base + static_cast<long long>(m_r1) * K;

  u32 acc_lo[NREGS], acc_hi[NREGS];
  #pragma unroll
  for (int r = 0; r < NREGS; ++r) acc_lo[r] = 0u;
  init_high_words(acc_hi);

  if (n_steps > 0) {
    const int n_half = 2 * n_steps;
    const int8_t* b_src = V_pack + (static_cast<size_t>(bj) * n_tiles_32 + nt * NB) * k_tiles * 8192ULL + static_cast<size_t>(ks_beg) * 16384ULL;
    const size_t b_col = static_cast<size_t>(k_tiles) * 8192ULL;
    // half stage h: limbs 0 to 3 (h even) or 4 to 7 of B
    auto load_half = [&](int slot, int h) {
      int8_t* dst = sB_base + static_cast<size_t>(slot) * F::HALF_STAGE + ((tid >> 6) * NB) * 1024 + ((tid & 63) << 4);
      const int8_t* src = b_src + static_cast<size_t>(h >> 1) * 16384ULL + ((h & 1) << 12) + (tid << 4);
      #pragma unroll
      for (int b = 0; b < NB; ++b) {
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
          #pragma unroll
          for (int q = 0; q < 2; ++q)
            cp_async_16b_uncond(dst + ((kh * 4 + q * 2) * NB + b) * 1024, src + static_cast<size_t>(b) * b_col + kh * 8192 + q * 2048);
        }
      }
    };
    auto load_A = [&](PrefetchA (&p)[2], int step) {
      load_prefetch_a(p[0], row0_ptr, row1_ptr, (ks_beg + step) << 6, t);
      load_prefetch_a(p[1], row0_ptr, row1_ptr, ((ks_beg + step) << 6) + 32, t);
    };

    PrefetchA pf[2];
    load_A(pf, 0);
    #pragma unroll
    for (int h = 0; h < HS; ++h) {
      if (h < n_half) load_half(h, h);
      if (HS == 3 || (h & 1)) cp_async_commit();
    }
    int s0 = 0;

    for (int step = 0; step < n_steps; ++step) {
      const int s1 = (s0 + 1 == HS) ? 0 : s0 + 1;
      if constexpr (HS == 4) { if (step == 0) cp_async_wait<1>(); else cp_async_wait<0>(); }
      else cp_async_wait<2>();
      __syncthreads();
      if constexpr (HS == 4) {  // the stage of the last step takes B of the next step
        if (step > 0) {
          const int old = (s0 == 0) ? 2 : 0;
          if (step + 1 < n_steps) { load_half(old, 2 * step + 2); load_half(old + 1, 2 * step + 3); }
          cp_async_commit();
        }
      }

      u32 rA[2][8][4];
      unpack_prefetch_to_rA(pf[0], rA[0]);
      unpack_prefetch_to_rA(pf[1], rA[1]);
      #pragma unroll
      for (int i = 0; i < 8; ++i) { fence_rA(rA[0][i]); fence_rA(rA[1][i]); }
      fence_regs(acc_lo);
      if constexpr (F::NEXT_A == 1) { if (step + 1 < n_steps) load_A(pf, step + 1); }  // the loads run during the MMAs

      constexpr uint32_t LIMB = static_cast<uint32_t>(NB * 1024), KHALF = 4u * LIMB;
      // MMAs of limbs i0 <= i < i1 of A and 4 jh <= j < 4 jh + 4 of B with i + j < 8, from the skip-th on, at most n
      auto pairs = [&](int jh, int i0, int i1, int skip, int n) {
        const uint64_t db = make_desc_sw32(sB_base + static_cast<size_t>(jh ? s1 : s0) * F::HALF_STAGE);
        int c = 0;
        wg_arrive();
        #pragma unroll
        for (int jl = 0; jl < 4; ++jl) {
          const uint64_t db_k0 = desc_add_bytes(db, jl * LIMB), db_k1 = desc_add_bytes(db, KHALF + jl * LIMB);
          #pragma unroll
          for (int i = 0; i < 8; ++i) {
            if (i < i0 || i >= i1 || i + 4 * jh + jl > 7) continue;
            if (c >= skip && c < skip + n) mma64_rs<NT>(acc_lo, acc_hi, i + 4 * jh + jl, rA[0][i], rA[1][i], db_k0, db_k1);
            ++c;
          }
        }
        wg_commit();
      };
      auto keep_A = [&](int i0, int i1) {  // the running MMAs still read these registers
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh)
          #pragma unroll
          for (int i = i0; i < i1; ++i)
            #pragma unroll
            for (int r = 0; r < 4; ++r) keep(rA[kh][i][r]);
      };
      if constexpr (F::NEXT_A == 2) {
        if (step + 1 < n_steps) load_prefetch_a(pf[1], row0_ptr, row1_ptr, ((ks_beg + step + 1) << 6) + 32, t); else pf[1] = PrefetchA{};
        pairs(0, 4, 8, 0, 99);
        pairs(0, 0, 4, 0, 1);
        cute::warpgroup_wait<1>();
        keep_A(4, 8);
        if (step + 1 < n_steps) load_prefetch_a(pf[0], row0_ptr, row1_ptr, (ks_beg + step + 1) << 6, t); else pf[0] = PrefetchA{};
        pairs(0, 0, 4, 1, 99);
      } else {
        pairs(0, 0, 8, 0, 99);
      }
      if constexpr (HS == 3) { cp_async_wait<1>(); __syncthreads(); }
      pairs(1, 0, 4, 0, 99);
      #pragma unroll
      for (int r = 0; r < NREGS; ++r) keep(acc_hi[r]);

      if constexpr (HS == 3) {
        cute::warpgroup_wait<1>();
        __syncthreads();
        if (2 * step + HS < n_half) load_half(s0, 2 * step + HS);
        cp_async_commit();
      }
      cute::warpgroup_wait<0>();
      keep_A(0, F::NEXT_A == 2 ? 4 : 8);
      fence_regs(acc_lo);
      if constexpr (F::NEXT_A == 0) { if (step + 1 < n_steps) load_A(pf, step + 1); else { pf[0] = PrefetchA{}; pf[1] = PrefetchA{}; } }
      if constexpr (HS == 3) {
        __syncthreads();
        if (2 * step + 1 + HS < n_half) load_half(s1, 2 * step + 1 + HS);
        cp_async_commit();
      }
      s0 += 2; if (s0 >= HS) s0 -= HS;
    }
  }

  const long long fbase = bi * static_cast<long long>(M) * N;
  int64_t* z_base = Z_out + fbase;
  if constexpr (MASKED) {
    u32* s_lo = reinterpret_cast<u32*>(sB_base) + tid;
    u32* s_hi = s_lo + static_cast<size_t>(NREGS) * 128ULL;
    if constexpr (F::STAGE_OUTPUTS) {
      __syncthreads();
      #pragma unroll
      for (int r = 0; r < NREGS; ++r) { s_lo[static_cast<size_t>(r) << 7] = acc_lo[r]; s_hi[static_cast<size_t>(r) << 7] = acc_hi[r]; }
    }
    auto acc = [&](int r) -> u64 {
      if constexpr (F::STAGE_OUTPUTS) return (static_cast<u64>(s_hi[static_cast<size_t>(r) << 7]) << 32) | s_lo[static_cast<size_t>(r) << 7];
      else return (static_cast<u64>(acc_hi[r]) << 32) | acc_lo[r];
    };
    #pragma unroll (F::UNROLL)
    for (int c = 0; c < NT / 8; ++c) {
      const int col0 = n0 + (c << 3) + (t << 1);
      u64 v0a = acc((c << 2) + 0), v0b = acc((c << 2) + 1), v1a = acc((c << 2) + 2), v1b = acc((c << 2) + 3);
      const long long off0 = static_cast<long long>(m_r0) * N + col0, off1 = static_cast<long long>(m_r1) * N + col0;
      u64 s0a, s0b, s1a, s1b;
      draw4<RNG>(mblk, seed, static_cast<u64>(fbase + off0), &s0a, &s0b, &s1a, &s1b);
      if constexpr (OP_MODE == 0) {
        v0a = opaque_add_u64(v0a, s0a); v0b = opaque_add_u64(v0b, s0b); v1a = opaque_add_u64(v1a, s1a); v1b = opaque_add_u64(v1b, s1b);
      } else {
        v0a = opaque_sub_u64(v0a, s0a); v0b = opaque_sub_u64(v0b, s0b); v1a = opaque_sub_u64(v1a, s1a); v1b = opaque_sub_u64(v1b, s1b);
      }
      *reinterpret_cast<ulonglong2*>(z_base + off0) = make_ulonglong2(v0a, v0b);
      *reinterpret_cast<ulonglong2*>(z_base + off1) = make_ulonglong2(v1a, v1b);
    }
  } else {
    #pragma unroll
    for (int c = 0; c < NT / 8; ++c) {
      const int col0 = n0 + (c << 3) + (t << 1);
      const int r00 = (c << 2) + 0, r01 = (c << 2) + 1, r10 = (c << 2) + 2, r11 = (c << 2) + 3;
      u64 v0a = (static_cast<u64>(acc_hi[r00]) << 32) | acc_lo[r00], v0b = (static_cast<u64>(acc_hi[r01]) << 32) | acc_lo[r01];
      u64 v1a = (static_cast<u64>(acc_hi[r10]) << 32) | acc_lo[r10], v1b = (static_cast<u64>(acc_hi[r11]) << 32) | acc_lo[r11];
      const long long off0 = static_cast<long long>(m_r0) * N + col0, off1 = static_cast<long long>(m_r1) * N + col0;
      const ulonglong2 prev0 = *reinterpret_cast<const ulonglong2*>(z_base + off0), prev1 = *reinterpret_cast<const ulonglong2*>(z_base + off1);
      v0a = opaque_add_u64(prev0.x, v0a); v0b = opaque_add_u64(prev0.y, v0b); v1a = opaque_add_u64(prev1.x, v1a); v1b = opaque_add_u64(prev1.y, v1b);
      *reinterpret_cast<ulonglong2*>(z_base + off0) = make_ulonglong2(v0a, v0b);
      *reinterpret_cast<ulonglong2*>(z_base + off1) = make_ulonglong2(v1a, v1b);
    }
  }
}

// One LLM layer: query heads G, key-value heads Gk, outputs M x N, inner dimension K
struct Shape { long long G, Gk; int M, K, N, causal; };

template <class RNG, class F, int OP_MODE, bool NSWIZ>
void pass(const Shape& s, const int64_t* P, const int8_t* vp, int64_t* Z, u64 seed) {
  static const cudaError_t set = cudaFuncSetAttribute(pv_limb_kernel<RNG, F, OP_MODE, NSWIZ>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(F::SMEM));
  check(set);
  const unsigned m = s.M / 64, n = s.N / F::NT;
  pv_limb_kernel<RNG, F, OP_MODE, NSWIZ><<<NSWIZ ? dim3(n, m, s.G) : dim3(m, n, s.G), 128, F::SMEM>>>(
      P, vp, Z, nullptr, s.G, s.Gk, s.G / s.Gk, s.M, s.K, s.N, s.causal, seed, nullptr, 0);
}
template <class F, bool NSWIZ>
void product(const Shape& s, const int64_t* P, const int8_t* vp0, const int8_t* vp1, int64_t* Z, u64 seed) {
  const long long np = s.G * s.M * s.K, nz = s.G * s.M * s.N;
  pass<PhiloxStream, F, 1, NSWIZ>(s, P, vp1, Z + nz, seed);
  pass<NoDrawStream, F, 2, NSWIZ>(s, P + np, vp0, Z + nz, 0);
  pass<NoDrawStream, F, 2, NSWIZ>(s, P + np, vp1, Z + nz, 0);
  pass<PhiloxStream, F, 0, NSWIZ>(s, P, vp0, Z, seed);
}

template <class F, bool NSWIZ>
void run(const char* product_name, const char* model, int prompt, const Shape& s) {
  const long long np = s.G * s.M * s.K, nv = s.Gk * s.K * s.N, nz = s.G * s.M * s.N;
  Buffer<int64_t> P(2 * np), V(2 * nv), Z(2 * nz), Z_limb(2 * nz);
  Buffer<int8_t> vp0(8 * nv), vp1(8 * nv);
  shares(P, np, 1, s.causal == 2 ? s.K : 0);
  shares(V, nv, 2);
  check(s.causal == 2 ? llmsw_pv_prep_only_launch(V, vp0, vp1, 1, s.Gk, s.K, s.N, 3, nullptr, 0, 0) : llmsw_qk_prep_only_launch(V, vp0, vp1, 1, s.Gk, s.K, s.N, 3, nullptr, 0, 0));
  auto software = [&] { llmsw_pv_passes_only_launch(P, vp0, vp1, Z, nullptr, 1, s.G, s.Gk, s.M, s.K, s.N, s.causal, 4, nullptr, 0, NSWIZ, 0); };
  auto limbs = [&] { product<F, NSWIZ>(s, P, vp0, vp1, Z_limb, 4); };
#if EXACT
  software(); limbs();
  printf("%s,%s,%d: %d of %lld outputs differ\n", product_name, model, prompt, different(Z, Z_limb, nz, nz, s.causal == 1 ? s.N : 0), nz);
#else
  const double a = median_us(software), b = median_us(limbs), c = median_us(limbs), d = median_us(software);
  printf("%s,%s,%d,%.3f,%.3f\n", product_name, model, prompt, (a + d) / 2, (b + c) / 2);
#endif
  fflush(stdout);
}
}  // namespace limb

int main() {
  using namespace limb;
  maskedml_knob_set("MASKEDML_MASK_RNG", "philox");
  if (!EXACT) puts("product,model,prompt,software,latc");
  for (int model = 0; model < 2; ++model) {
    const char* name = model ? "Qwen3-14B" : "Llama-3-8B";
    const int heads = model ? 40 : 32;
    for (int S = 128; S <= 4096; S *= 2) {
      const Shape pv{heads, 8, S, S, 128, 2};
      if (S <= 512) run<Form32, true>("PV", name, S, pv);
      else if (model == 0 || S < 4096) run<Form64, true>("PV", name, S, pv);
      else run<Form128, true>("PV", name, S, pv);
      if (S == 128) run<Form32, false>("QK", name, S, {heads, 8, S, 128, S, 1});
    }
  }
}
