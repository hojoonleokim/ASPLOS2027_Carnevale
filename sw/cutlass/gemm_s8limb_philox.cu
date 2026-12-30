// gemm_s8limb_impl.cuh with masks from Philox
#include "gemm_s8limb_launch.h"
#include "mask_stream.cuh"
using GemmMaskRng = PhiloxStream;
#define GEMM_MASK_NAMESPACE gemm_philox
#include "gemm_s8limb_impl.cuh"

void gemm_philox::set_root(const unsigned int* rk) {}
