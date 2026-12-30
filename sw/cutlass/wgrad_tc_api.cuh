// Interface of wgrad_tc_wgmma.cu
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace nonllm_tc {
inline size_t wgrad_rhs_u8_bytes(long long K, int Cout) {
  const long long k_tiles = (K + 31) / 32;
  const long long n_tiles_32 = (2LL * Cout + 31) / 32;
  return static_cast<size_t>(k_tiles * n_tiles_32 * 8LL * 1024LL);
}

// Part of K for each thread block, a multiple of 32
inline long long wgrad_tc_kslice(long long K, int splits) {
  const long long k_tiles = (K + 31) / 32;
  const long long tiles_per_sp = (k_tiles + splits - 1) / splits;
  return tiles_per_sp * 32LL;
}

int wgrad_tc_choose_splits(int M2, int Cout2, long long K);

void wgrad_tc_install_aes_root(const unsigned int* rk);

void wgrad_rhs_u8_launch(
    const int64_t* g, unsigned long long seed_r, uint8_t* rhs_u8,
    int n, int Cout, long long L,
    long long gsn, long long gsc, long long gsh, long long gsw, int OW,
    const int64_t* sd, long long sbase, cudaStream_t stream);

void wgrad_tc_wgmma_launch(
    const int64_t* x, const uint8_t* rhs_u8, int64_t* products,
    int n, int Cin, int H, int W, int KH, int KW,
    int OH, int OW, int ph, int pw, int sh, int sw,
    int Cout2, int splits,
    long long xsn, long long xsc, long long xsh, long long xsw,
    cudaStream_t stream);

void wgrad_fin_launch(
    const int64_t* prod, unsigned long long seed_m, int64_t* z,
    int splits, long long M, int Cout, int ts_k, unsigned long long seed,
    const int64_t* sd, long long sbase, cudaStream_t stream);

} // namespace nonllm_tc
