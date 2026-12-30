// Truncation of an output tile of the wgmma GEMM
#pragma once
#include "mask_stream.cuh"
#include "trunc_ts.cuh"
#include <cstdint>
#include <cute/tensor.hpp>

template <class RNG> struct wgl_one_word_ts {
  static constexpr bool value = !mask_is_nodraw<RNG>::value;
};

template <int kAcc, int G, class RNG, class Layout>
CUTE_DEVICE void wgl_ts1_tile(const MaskBlock<RNG>& mblk, unsigned long long seed, const unsigned long long* acc, const Layout& lay,
                              int m0, int n0, int M, int N, int Mhalf, const int64_t* cconst, const int64_t* bias,
                              const int64_t* res, int64_t* C, int log2_div) {
  using cute::get;
  static_assert(kAcc == 64 && 32 % G == 0, "a thread holds 32 share pairs");
  const int row0 = m0 + get<0>(lay(0));
  if (row0 + 8 >= M) return;
  const long long half = (long long)Mhalf * N;
#define WGL_TS1_E const int p = gr * G + j, e = (p >> 1) * 4 + (p & 1), n = n0 + get<1>(lay(e))
#define WGL_TS1_I0 const int row = m0 + get<0>(lay(e)); \
  const long long i0 = ((long long)(row >> 4) * 8 + (long long)(row & 7)) * (long long)N + n
  RNG st;
  mask_init(&st, mblk, seed,
            (unsigned long long)(((long long)(row0 >> 4) * 8 + (long long)(row0 & 7)) * (long long)N + (n0 + get<1>(lay(0)))), 0);
  CUTE_UNROLL
  for (int gr = 0; gr < 32 / G; ++gr) {
    unsigned long long cv[G], bv[G], r0[G], r1[G];
    CUTE_UNROLL
    for (int j = 0; j < G; ++j) {
      WGL_TS1_E;
      cv[j] = (unsigned long long)cconst[n];
      bv[j] = 0ULL;
    }
    if (bias != nullptr) {
      CUTE_UNROLL
      for (int j = 0; j < G; ++j) {
        WGL_TS1_E;
        bv[j] = (unsigned long long)bias[n];
      }
    }
    CUTE_UNROLL
    for (int j = 0; j < G; ++j) {
      const int p = gr * G + j, e = (p >> 1) * 4 + (p & 1);
      ts::ts1_biased_st(&st, acc[e] + cv[j], acc[e + 2] + cv[j], log2_div, &r0[j], &r1[j]);
      r0[j] += bv[j];
    }
    if (res != nullptr) {
      CUTE_UNROLL
      for (int j = 0; j < G; ++j) {
        WGL_TS1_E;
        WGL_TS1_I0;
        r0[j] += (unsigned long long)res[i0];
        r1[j] += (unsigned long long)res[i0 + half];
      }
    }
    CUTE_UNROLL
    for (int j = 0; j < G; ++j) {
      WGL_TS1_E;
      WGL_TS1_I0;
      C[i0] = (int64_t)r0[j];
      C[i0 + half] = (int64_t)r1[j];
    }
  }
#undef WGL_TS1_E
#undef WGL_TS1_I0
}
