// softmax_cuda_impl.cuh with masks from Philox
#include "softmax_cuda_impl.cuh"
#include "softmax_cuda_launch.h"

template void softmax_exp_sum_masked_launch_rng<PhiloxStream>(
    const int64_t* x, const int64_t* mx, const int64_t* am, int64_t* exp_vals,
    int64_t* sum, long long P, long long Sk, int T, long long S, long long cthr,
    int nbits, int lanes, int rounds, int preshift, bool tree, long long hS,
    long long mq, long long past_q, unsigned long long seed_ltz,
    unsigned long long seed_exp, bool causal, const int64_t* starts,
    const int64_t* device_seeds, long long seed_offset, cudaStream_t stream,
    int64_t* part_sum);

template void softmax_normalize_launch_rng<PhiloxStream>(
    const int64_t* exp_vals, const int64_t* rec, int64_t* out, long long P,
    long long Sk, long long S, unsigned long long seed,
    const int64_t* device_seeds, long long seed_offset, cudaStream_t stream);

template void softmax_bert128_fused_launch_rng<PhiloxStream>(
    const int64_t* x, int64_t* exp_vals, int64_t* rec,
    long long P, int T, long long S, long long cthr,
    int amax_nbits, int amax_rounds, int amax_preshift,
    int sm_nbits, int sm_rounds, int sm_preshift,
    int lanes, bool tree,
    long long KC, long long K3, long long K2, long long K1, long long K0,
    int log2S, int newton, long long rnd,
    const unsigned long long* seeds30,
    const int64_t* device_seeds, long long seed_offset, cudaStream_t stream);

template <> void softmax_set_root<PhiloxStream>(const unsigned int* rk) {}

#ifdef MASKEDML_ENABLE_HWFIFO

template void softmax_exp_sum_masked_launch_rng<HwFifoStream>(
    const int64_t* x, const int64_t* mx, const int64_t* am, int64_t* exp_vals,
    int64_t* sum, long long P, long long Sk, int T, long long S, long long cthr,
    int nbits, int lanes, int rounds, int preshift, bool tree, long long hS,
    long long mq, long long past_q, unsigned long long seed_ltz,
    unsigned long long seed_exp, bool causal, const int64_t* starts,
    const int64_t* device_seeds, long long seed_offset, cudaStream_t stream,
    int64_t* part_sum);

template void softmax_normalize_launch_rng<HwFifoStream>(
    const int64_t* exp_vals, const int64_t* rec, int64_t* out, long long P,
    long long Sk, long long S, unsigned long long seed,
    const int64_t* device_seeds, long long seed_offset, cudaStream_t stream);

template void softmax_bert128_fused_launch_rng<HwFifoStream>(
    const int64_t* x, int64_t* exp_vals, int64_t* rec,
    long long P, int T, long long S, long long cthr,
    int amax_nbits, int amax_rounds, int amax_preshift,
    int sm_nbits, int sm_rounds, int sm_preshift,
    int lanes, bool tree,
    long long KC, long long K3, long long K2, long long K1, long long K0,
    int log2S, int newton, long long rnd,
    const unsigned long long* seeds30,
    const int64_t* device_seeds, long long seed_offset, cudaStream_t stream);

template <> void softmax_set_root<HwFifoStream>(const unsigned int* rk) {}
#endif
