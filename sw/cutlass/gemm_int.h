// Interface of gemm_int.cu and gemm_s8limb_impl.cuh
#ifndef __GEMMINT__
#define __GEMMINT__

#include <cstdint>

struct GemmS8LimbExactParams {
  const int8_t *A;
  const int8_t *B;
  const int64_t *cconst;  // [N]: correction for the centered limbs
  int64_t *C;             // [M, N] row-major
  int M, K, N, NL, LVLS;
  int log2_div;
  const int64_t *bias;    // [N] or null: bias, added to share 0 after
  int Mhalf;
  const int64_t *res;
  const int64_t *sint;
  const int64_t *pre_add; // [M, N] or null: added before the truncation
  int tile_base;
  int ntiles_n;
  int akcat;
  int bkcat;              // B is [N, LVLS * K], highest level first
  int bh = 0;
  int bg = 1;
  int bshift = 0;
  long long bsA = 0;
  long long bsB = 0;
  long long bsC = 0;
  long long bsCC = 0;
  unsigned long long ts1_seed = 0;
  const long long *ts1_seed_dev = nullptr;
  long long ts1_seed_off = 0;
  int ts1_pair = 0;
  // set to 1 by a launcher that truncates in the kernel
  int *ts1_fused_out = nullptr;
  int a_perm = 0;

  void ts1_decline() {
    if (ts1_fused_out == nullptr) return;
    ts1_pair = 0;
    log2_div = 0;
    bias = nullptr;
    res = nullptr;
  }
  void ts1_confirm() {
    if (ts1_pair && ts1_fused_out) *ts1_fused_out = 1;
  }
#ifdef MASKEDML_MASKED_BMM
  int64_t *fz0 = nullptr;
  int64_t *fz1 = nullptr;
  unsigned long long fseed = 0;
  const int64_t *fseedp = nullptr;
  int fseed_idx = 0;
  long long fcm = 0;
  long long fmask2 = 0;
  int fk2 = 0;
  int adedup = 0;
  const int64_t *cconst2 = nullptr;
  int gsep = 0;
  int fmask = 0;
  int fadd = 0;
#endif
};

#ifdef __CUDACC__
__device__ __forceinline__ unsigned long long
maskedml_ts1_seed(const GemmS8LimbExactParams &p) {
    return p.ts1_seed_dev ? (unsigned long long)p.ts1_seed_dev[p.ts1_seed_off]
                          : p.ts1_seed;
}
#endif

void cutlass_gemm64_strided(int64_t *A, int64_t *B, int64_t *C, int M, int K, int N,
                            int lda, int ldb, int ldc,
                            long long bsA, long long bsB, long long bsC, int batch);
bool cutlass_gemm64(int64_t *A, int64_t *B, int64_t *C,
                        int M, int K, int N, bool isRowMajor);
void cutlass_gemm_s8limb_exact(const int8_t *A, const int8_t *B,
                               const int64_t *cconst, int64_t *C,
                               int M, int K, int N, int NL, int LVLS,
                               int log2_div,
                               const int64_t *bias = nullptr, int Mhalf = 0,
                               const int64_t *res = nullptr,
                               int akcat = 0, int bkcat = 0,
                               unsigned long long ts1_seed = 0,
                               int *fused_out = nullptr, int a_perm = 0,
                               const long long *ts1_seed_dev = nullptr,
                               long long ts1_seed_off = 0);
void cutlass_gemm_s8limb_exact_batched(const int8_t *A, const int8_t *B,
                                       const int64_t *cconst, int64_t *C,
                                       int M, int K, int N,
                                       int bh, int bg, int bshift,
                                       long long bsA, long long bsB,
                                       long long bsCC,
                                       const int64_t *res_acc,
                                       int64_t *z0 = nullptr,
                                       unsigned long long zseed = 0,
                                       int fadd = 0,
                                       const int64_t *zseedp = nullptr,
                                       int zseed_idx = 0);
bool cutlass_gemm_s8limb_exact_scatter(const int8_t *A, const int8_t *B,
                                       const int64_t *cconst, int64_t *C,
                                       int M, int K, int N, int NL, int LVLS,
                                       int log2_div, const int64_t *bias,
                                       int Mhalf, const int64_t *res,
                                       const int64_t *cmap, int n_valid,
                                       long long ldc, int akcat, int bkcat,
                                       unsigned long long ts1_seed = 0,
                                       const long long *ts1_seed_dev = nullptr,
                                       long long ts1_seed_off = 0);
void int8limb_decompose(int64_t *x, int8_t *out, long flat, int NL);
void int8limb_decompose_perm(int64_t *x, int8_t *out, long flat, int NL,
                             long K, long Mhalf);

#endif
