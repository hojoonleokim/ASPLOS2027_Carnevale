// Interface of bert_bmm_h64_tc_wgmma.cu
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace nonllm_tc {
struct BertBmmH64Params {
  const int64_t* x;
  const int64_t* y;
  int64_t* out;
  long long h, G, M, K, N;
  long long xs0, xsg, xsm, xsk;
  long long ys0, ysg, ysk, ysn;
  long long yrep;
  unsigned long long seed_r;
  unsigned long long seed_s;
  const int64_t* device_seeds;
  long long seed_offset;
  int fin_k;
  int fin_k2;
  long long cmul;
  unsigned long long seed_t;
  unsigned long long seed_t2;
};

bool bert_bmm_h64_supported(long long h, long long G, long long M, long long K, long long N);

// Return 0 if the shape is not supported, 1 without truncation, 2 with truncation
int bert_bmm_h64_tc_launch(const BertBmmH64Params& p, cudaStream_t stream);

void maskedml_aes_set_root_bert_bmm_h64(const unsigned int* rk);

}  // namespace nonllm_tc
