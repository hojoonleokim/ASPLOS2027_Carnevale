// Launchers of the softmax kernels
#include "mask_stream.cuh"
#include "softmax_cuda_launch.h"

void softmax_exp_sum_masked_launch(
    const int64_t* x, const int64_t* mx, const int64_t* am, int64_t* exp_vals,
    int64_t* sum, long long P, long long Sk, int T, long long S, long long cthr,
    int nbits, int lanes, int rounds, int preshift, bool tree, long long hS,
    long long mq, long long past_q, unsigned long long seed_ltz,
    unsigned long long seed_exp, bool causal, const int64_t* starts,
    const int64_t* device_seeds, long long seed_offset, cudaStream_t stream,
    int64_t* part_sum = nullptr) {
    MASKEDML_MASK_DISPATCH((softmax_exp_sum_masked_launch_rng<RNGSEL>(
        x, mx, am, exp_vals, sum, P, Sk, T, S, cthr, nbits, lanes, rounds,
        preshift, tree, hS, mq, past_q, seed_ltz, seed_exp, causal, starts,
        device_seeds, seed_offset, stream, part_sum)));
}

void softmax_normalize_launch(const int64_t* exp_vals, const int64_t* rec,
                              int64_t* out, long long P, long long Sk,
                              long long S, unsigned long long seed,
                              const int64_t* device_seeds,
                              long long seed_offset, cudaStream_t stream) {
    MASKEDML_MASK_DISPATCH((softmax_normalize_launch_rng<RNGSEL>(
        exp_vals, rec, out, P, Sk, S, seed, device_seeds, seed_offset,
        stream)));
}

void softmax_bert128_fused_launch(
    const int64_t* x, int64_t* exp_vals, int64_t* rec,
    long long P, int T, long long S, long long cthr,
    int amax_nbits, int amax_rounds, int amax_preshift,
    int sm_nbits, int sm_rounds, int sm_preshift,
    int lanes, bool tree,
    long long KC, long long K3, long long K2, long long K1, long long K0,
    int log2S, int newton, long long rnd,
    const unsigned long long* seeds30,
    const int64_t* device_seeds, long long seed_offset,
    cudaStream_t stream) {
    MASKEDML_MASK_DISPATCH((softmax_bert128_fused_launch_rng<RNGSEL>(
        x, exp_vals, rec, P, T, S, cthr,
        amax_nbits, amax_rounds, amax_preshift,
        sm_nbits, sm_rounds, sm_preshift,
        lanes, tree, KC, K3, K2, K1, K0, log2S, newton, rnd,
        seeds30, device_seeds, seed_offset, stream)));
}

void maskedml_aes_set_root(const unsigned int* rk) {
    softmax_set_root<PhiloxStream>(rk);
    softmax_set_root<ChaChaStream>(rk);
    softmax_set_root<maskedml_aes::AesStream>(rk);
#ifdef MASKEDML_ENABLE_HWFIFO
    softmax_set_root<HwFifoStream>(rk);
#endif
}
