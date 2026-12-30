// Interface of conv_tc_wgmma.cu
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#else
struct CUstream_st;
typedef CUstream_st* cudaStream_t;
#endif

namespace nonllm_tc {
// Tensors [N, C, H, W] and filters [CO, CI, FH, FW] with any strides
struct Tensor4DView {
  const int64_t* ptr;
  int64_t sN, sC, sH, sW;
};

struct Tensor4DMutView {
  int64_t* ptr;
  int64_t sN, sC, sH, sW;
};

struct Filter4DView {
  const int64_t* ptr;
  int64_t sCO, sCI, sFH, sFW;
};

inline Tensor4DView make_view_nhwc(const int64_t* p, int /*N*/, int C, int H, int W) {
  return {p, (int64_t)H * W * C, 1, (int64_t)W * C, (int64_t)C};
}
inline Tensor4DMutView make_mut_nhwc(int64_t* p, int /*N*/, int C, int H, int W) {
  return {p, (int64_t)H * W * C, 1, (int64_t)W * C, (int64_t)C};
}
inline Filter4DView make_filter_ohwi(const int64_t* p, int /*CO*/, int CI, int FH, int FW) {
  return {p, (int64_t)FH * FW * CI, 1, (int64_t)FW * CI, (int64_t)CI};
}

// Size, stride, and padding
struct Conv2DDesc {
  int n;
  int CI, CO;
  int H, W;
  int FH, FW;
  int sh, sw;
  int ph, pw;
  int OH, OW;
};

inline Conv2DDesc make_conv_desc(
    int n, int CI, int CO, int H, int W,
    int FH, int FW, int sh, int sw, int ph, int pw) {
  Conv2DDesc d;
  d.n = n; d.CI = CI; d.CO = CO; d.H = H; d.W = W;
  d.FH = FH; d.FW = FW; d.sh = sh; d.sw = sw; d.ph = ph; d.pw = pw;
  d.OH = (H + 2 * ph - FH) / sh + 1;
  d.OW = (W + 2 * pw - FW) / sw + 1;
  return d;
}

void conv_tc_install_aes_root(const unsigned int* rk);

// Product of a masked image and masked weights (training)
size_t conv_ss_packed_w_bytes(int CO, int CI, int FH, int FW);

void launch_conv_prep_w_ss_u8(
    Filter4DView w, int CO, int CI, int FH, int FW,
    uint8_t* w_packed, uint64_t seed_r, const int64_t* sd, int64_t sbase,
    cudaStream_t stream,
    bool flip_hw = false);

void launch_conv_ss_tc_wgmma(
    Tensor4DView x, Filter4DView w, Tensor4DMutView out,
    const Conv2DDesc& d, uint8_t* w_packed_ws,
    uint64_t seed_r, uint64_t seed_s,
    const int64_t* sd, int64_t sbase,
    cudaStream_t stream,
    bool flip_hw,
    int log2_div,
    uint64_t seed_ts);

size_t conv_pub_packed_w_bytes(int CO, int CI, int FH, int FW, int lvls);

void launch_conv_prep_w_pub_s8(
    Filter4DView w, int CO, int CI, int FH, int FW,
    int lvls,
    int8_t* w_packed, cudaStream_t stream);

void launch_conv_pub_tc_wgmma(
    Tensor4DView x, const int8_t* w_packed, int lvls,
    Tensor4DMutView out, const Conv2DDesc& d,
    int log2_div, int split_k, uint64_t seed_ts, const int64_t* sd, int64_t sbase,
    cudaStream_t stream);

}  // namespace nonllm_tc
