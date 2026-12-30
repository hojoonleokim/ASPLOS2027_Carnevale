// gemm_s8limb_impl.cuh with masks from ChaCha20
#include "gemm_s8limb_launch.h"
#include "mask_stream.cuh"
using GemmMaskRng = ChaChaStream;
#define GEMM_MASK_NAMESPACE gemm_chacha20
#include "gemm_s8limb_impl.cuh"

void gemm_chacha20::set_root(const unsigned int* rk) {
    MASKEDML_AES_ROOT_INSTALL(rk);
}
