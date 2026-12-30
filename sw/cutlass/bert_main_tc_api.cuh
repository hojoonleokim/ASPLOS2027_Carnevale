// Interface of bert_main_kouter_tc_wgmma.cu
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace nonllm_tc {
inline size_t bert_main_wpack_bytes(int N, int K) {
  return static_cast<size_t>(N / 32) * static_cast<size_t>(K / 32) * 2ULL * 1024ULL;
}

inline size_t bert_main_wpack_lvl2_bytes(int n_lv3_tiles, int K) {
  return static_cast<size_t>(n_lv3_tiles) * static_cast<size_t>(K / 32) * 1024ULL;
}

inline int bert_main_default_splitk(int M, int K, int N) {
  const int m_tiles = M / 64;
  const int n_tiles = N / 32;
  const int k_tiles = K / 32;
  const int base_ctas = m_tiles * n_tiles;
  if (K >= 16384) {
    return (k_tiles >= 12) ? 12 : k_tiles;
  }
  if (K >= 2048) {
    return (k_tiles >= 4) ? 4 : k_tiles;
  }
  if (base_ctas >= 256) {
    return 1;
  }
  return (k_tiles >= 2) ? 2 : 1;
}

inline size_t bert_main_partial_bytes(int M, int N, int sk) {
  if (sk <= 1) return 0;
  return static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(N) *
         sizeof(unsigned long long);
}

bool bert_main_supported(int M, int K, int N, int lvls);

void bert_main_prep_w_mixed_launch(const int64_t* W,
                                   int8_t* W_pack_01,
                                   int8_t* W_pack_2,
                                   const int32_t* tile_lv2_slot,
                                   int N, int K, long long swn, long long swk,
                                   cudaStream_t stream);

void bert_main_pack_bcat_launch(const int8_t* B_cat, int8_t* W_pack,
                                int N, int K, cudaStream_t stream);

struct BertMainKouterParams {
  const int64_t* A;
  const int8_t* W_pack;
  int64_t* C;             // [M, N]
  const int64_t* bias;    // [N] or null: added to share 0
  const int64_t* res;     // [M, N] or null: added after the truncation
  int M, K, N;
  int log2_div;           // shift of the truncation
  unsigned long long seed_ts;
  const int64_t* device_seeds;
  long long seed_offset;
  int splitk;
  // Columns that need three limb levels (null: none):
  const int8_t* W_pack_lvl2 = nullptr;
  const int32_t* tile_lv2_slot = nullptr;
};

// Return 0 if the shape is not supported, else 2
int bert_main_kouter_tc_launch(const BertMainKouterParams& p, cudaStream_t stream);

void maskedml_aes_set_root_bert_main(const unsigned int* rk);

}  // namespace nonllm_tc
