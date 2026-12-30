// Launch functions of the GEMM kernels, one set for each generator
#pragma once
#include "gemm_int.h"
#include "mask_stream.cuh"

namespace gemm_philox {
#ifdef MASKEDML_MASKED_BMM
void cutlass_gemm_s8limb_exact_batched(
    const int8_t* A, const int8_t* B, const int64_t* cconst, int64_t* C, int M,
    int K, int N, int bh, int bg, int bshift, long long bsA, long long bsB,
    long long bsCC, const int64_t* res_acc, int64_t* z0,
    unsigned long long zseed, int fadd, const int64_t* zseedp, int zseed_idx);
#endif
#ifndef MASKEDML_MASKED_BMM
void s8_set_splitk_override(int v);
void cutlass_gemm_s8limb_exact(
    const int8_t* A, const int8_t* B, const int64_t* cconst, int64_t* C, int M,
    int K, int N, int NL, int LVLS, int log2_div, const int64_t* bias,
    int Mhalf, const int64_t* res, int akcat, int bkcat,
    unsigned long long ts1_seed, int* fused_out, int a_perm, const long long* ts1_seed_dev, long long ts1_seed_off);
bool cutlass_gemm_s8limb_exact_scatter(
    const int8_t* A, const int8_t* B, const int64_t* cconst, int64_t* C, int M,
    int K, int N, int NL, int LVLS, int log2_div, const int64_t* bias,
    int Mhalf, const int64_t* res, const int64_t* cmap, int n_valid,
    long long ldc, int akcat, int bkcat, unsigned long long ts1_seed,
    const long long* ts1_seed_dev, long long ts1_seed_off);
#endif
void set_root(const unsigned int* rk);
} // namespace gemm_philox

namespace gemm_aes_4k {
#ifdef MASKEDML_MASKED_BMM
void cutlass_gemm_s8limb_exact_batched(
    const int8_t* A, const int8_t* B, const int64_t* cconst, int64_t* C, int M,
    int K, int N, int bh, int bg, int bshift, long long bsA, long long bsB,
    long long bsCC, const int64_t* res_acc, int64_t* z0,
    unsigned long long zseed, int fadd, const int64_t* zseedp, int zseed_idx);
#endif
#ifndef MASKEDML_MASKED_BMM
void s8_set_splitk_override(int v);
void cutlass_gemm_s8limb_exact(
    const int8_t* A, const int8_t* B, const int64_t* cconst, int64_t* C, int M,
    int K, int N, int NL, int LVLS, int log2_div, const int64_t* bias,
    int Mhalf, const int64_t* res, int akcat, int bkcat,
    unsigned long long ts1_seed, int* fused_out, int a_perm, const long long* ts1_seed_dev, long long ts1_seed_off);
bool cutlass_gemm_s8limb_exact_scatter(
    const int8_t* A, const int8_t* B, const int64_t* cconst, int64_t* C, int M,
    int K, int N, int NL, int LVLS, int log2_div, const int64_t* bias,
    int Mhalf, const int64_t* res, const int64_t* cmap, int n_valid,
    long long ldc, int akcat, int bkcat, unsigned long long ts1_seed,
    const long long* ts1_seed_dev, long long ts1_seed_off);
#endif
void set_root(const unsigned int* rk);
} // namespace gemm_aes_4k

namespace gemm_chacha20 {
#ifdef MASKEDML_MASKED_BMM
void cutlass_gemm_s8limb_exact_batched(
    const int8_t* A, const int8_t* B, const int64_t* cconst, int64_t* C, int M,
    int K, int N, int bh, int bg, int bshift, long long bsA, long long bsB,
    long long bsCC, const int64_t* res_acc, int64_t* z0,
    unsigned long long zseed, int fadd, const int64_t* zseedp, int zseed_idx);
#endif
#ifndef MASKEDML_MASKED_BMM
void s8_set_splitk_override(int v);
void cutlass_gemm_s8limb_exact(
    const int8_t* A, const int8_t* B, const int64_t* cconst, int64_t* C, int M,
    int K, int N, int NL, int LVLS, int log2_div, const int64_t* bias,
    int Mhalf, const int64_t* res, int akcat, int bkcat,
    unsigned long long ts1_seed, int* fused_out, int a_perm, const long long* ts1_seed_dev, long long ts1_seed_off);
bool cutlass_gemm_s8limb_exact_scatter(
    const int8_t* A, const int8_t* B, const int64_t* cconst, int64_t* C, int M,
    int K, int N, int NL, int LVLS, int log2_div, const int64_t* bias,
    int Mhalf, const int64_t* res, const int64_t* cmap, int n_valid,
    long long ldc, int akcat, int bkcat, unsigned long long ts1_seed,
    const long long* ts1_seed_dev, long long ts1_seed_off);
#endif
void set_root(const unsigned int* rk);
} // namespace gemm_chacha20
