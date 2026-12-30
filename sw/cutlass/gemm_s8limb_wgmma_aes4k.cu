// gemm_s8limb_wgmma_impl.cuh with masks from AES
#include "gemm_s8limb_wgmma_impl.cuh"

bool gemm_s8limb_wgmma_exec_aes4k(const WgLinArgs &a, int lvls, int kp, cudaStream_t stream) {
  return gemm_s8limb_wgmma_exec_rng<maskedml_aes::AesStream>(a, lvls, kp, stream);
}

void gemm_s8limb_wgmma_aes4k_set_root(const unsigned int *rk) {
  MASKEDML_AES_ROOT_INSTALL(rk);
}
