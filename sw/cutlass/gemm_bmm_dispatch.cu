// Selects the GEMM kernel for a product of two masked matrices
#include "gemm_s8limb_launch.h"
#include "mask_stream.cuh"

#ifdef MASKEDML_MASKED_BMM
void cutlass_gemm_s8limb_exact_batched(
    const int8_t* A, const int8_t* B, const int64_t* cconst, int64_t* C, int M,
    int K, int N, int bh, int bg, int bshift, long long bsA, long long bsB,
    long long bsCC, const int64_t* res_acc, int64_t* z0,
    unsigned long long zseed, int fadd, const int64_t* zseedp, int zseed_idx) {
    switch (mask_rng_choice()) {
    case MASK_RNG_PHILOX:
        return gemm_philox::cutlass_gemm_s8limb_exact_batched(
            A, B, cconst, C, M, K, N, bh, bg, bshift, bsA, bsB, bsCC, res_acc,
            z0, zseed, fadd, zseedp, zseed_idx);
    case MASK_RNG_CHACHA20:
        return gemm_chacha20::cutlass_gemm_s8limb_exact_batched(
            A, B, cconst, C, M, K, N, bh, bg, bshift, bsA, bsB, bsCC, res_acc,
            z0, zseed, fadd, zseedp, zseed_idx);
    default:
        return gemm_aes_4k::cutlass_gemm_s8limb_exact_batched(
            A, B, cconst, C, M, K, N, bh, bg, bshift, bsA, bsB, bsCC, res_acc,
            z0, zseed, fadd, zseedp, zseed_idx);
    }
}

#endif

void maskedml_aes_set_root_tc_pipeline(const unsigned int* rk);
void maskedml_aes_set_root(const unsigned int* rk) {
    gemm_philox::set_root(rk);
    gemm_aes_4k::set_root(rk);
    gemm_chacha20::set_root(rk);
    maskedml_aes_set_root_tc_pipeline(rk);
}
