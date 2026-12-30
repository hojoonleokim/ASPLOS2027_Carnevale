// gemm_s8limb_wgmma_impl.cuh with masks from ChaCha20
#include "gemm_s8limb_wgmma_impl.cuh"

bool gemm_s8limb_wgmma_exec_chacha(const WgLinArgs &a, int lvls, int kp, cudaStream_t stream) {
  return gemm_s8limb_wgmma_exec_rng<maskedml_chacha::ChaChaStream>(a, lvls, kp, stream);
}

void gemm_s8limb_wgmma_chacha_set_root(const unsigned int *rk) {
  MASKEDML_AES_ROOT_INSTALL(rk);
}
