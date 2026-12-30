// gemm_s8limb_impl.cuh with masks from AES
#include "gemm_s8limb_launch.h"
#include "mask_stream.cuh"
using GemmMaskRng = maskedml_aes::AesStream;
#define GEMM_MASK_NAMESPACE gemm_aes_4k
#include "gemm_s8limb_impl.cuh"

void gemm_aes_4k::set_root(const unsigned int* rk) {
    MASKEDML_AES_ROOT_INSTALL(rk);
}
