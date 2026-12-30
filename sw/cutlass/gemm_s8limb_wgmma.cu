// Selects the wgmma GEMM kernel (H100)
#include "gemm_s8limb_wgmma_impl.cuh"

bool gemm_s8limb_wgmma_exec_chacha(const WgLinArgs &a, int lvls, int kp, cudaStream_t stream);
bool gemm_s8limb_wgmma_exec_aes4k(const WgLinArgs &a, int lvls, int kp, cudaStream_t stream);

template <class RNG>
static bool wgl_dispatch_split_rng(const WgLinArgs &a, int lvls, int kp, cudaStream_t stream) {
  if constexpr (std::is_same<RNG, maskedml_chacha::ChaChaStream>::value) {
    return gemm_s8limb_wgmma_exec_chacha(a, lvls, kp, stream);
  } else if constexpr (std::is_same<RNG, maskedml_aes::AesStream>::value) {
    return gemm_s8limb_wgmma_exec_aes4k(a, lvls, kp, stream);
  } else {
    return gemm_s8limb_wgmma_exec_rng<RNG>(a, lvls, kp, stream);
  }
}

static int wg_tma_env() {
  MASKEDML_KNOB_INT(_k_c, "MASKEDML_S8_WG_TMA", 0);
  const int c = _k_c.get();
  return c;
}

template <class RNG>
bool gemm_s8limb_wgmma_try_rng(
    const int8_t *A, const int8_t *B, const int64_t *cconst, int64_t *C,
    const int64_t *bias, const int64_t *res, int M, int K, int N, int NL,
    int lvls, int log2_div, int Mhalf, cudaStream_t stream,
    unsigned long long ts1_seed,
    const long long *ts1_seed_dev, long long ts1_seed_off) {
  if (log2_div == 0 || !((M % 16) == 0 && Mhalf * 2 == M))
    return false;

  if (NL != WGL_NL) return false;
  if (lvls != 2 && lvls != 3) return false;
  if (M <= 0 || K <= 0 || N <= 0) return false;
  if ((K % WGL_BLK_K) != 0 || (N % WGL_NT) != 0) return false;
  if (log2_div < 0 || log2_div > ts::TS1_MAX_K) return false;   // one-word truncation
  {
    const double g = (double)K / WGL_BLK_K;
    if ((double)NL * (double)M * g >= 2147483648.0) return false;
    if ((double)lvls * (double)N * g >= 2147483648.0) return false;
  }
  if ((double)lvls * (double)K * 128.0 * 128.0 >= 2147483648.0) return false;

  int kp = (K >= 12288) ? 0 : 1;
  const long long kk = K, nn = N;
  if (M >= 2048 && K < 12288 && (kk >= 2 * nn || nn >= 2 * kk) &&
      (kk >= 2048 && nn >= 2048))
    kp = 2;
  const WgLinArgs a{A,           B,        cconst,   C,
                    bias,        res,      M,        K,
                    N,           log2_div, Mhalf,    ts1_seed,
                    ts1_seed_dev, ts1_seed_off};
  return wgl_dispatch_split_rng<RNG>(a, lvls, kp, stream);
}

bool gemm_s8limb_wgmma_try(
    const int8_t *A, const int8_t *B, const int64_t *cconst, int64_t *C,
    const int64_t *bias, const int64_t *res, int M, int K, int N, int NL,
    int lvls, int log2_div, int Mhalf, cudaStream_t stream,
    unsigned long long ts1_seed,
    const long long *ts1_seed_dev, long long ts1_seed_off) {
  if (log2_div > 0 && (M % 16) == 0 && Mhalf * 2 == M && NL == WGL_NL &&
      (lvls == 2 || lvls == 3) && M > 0 && K > 0 && N > 0 &&
      (K % WGL_BLK_K) == 0 && (N % WGL_NT) == 0 &&
      log2_div <= ts::TS1_MAX_K && wg_tma_env() &&
      ((((uintptr_t)A) | ((uintptr_t)B)) & 15) == 0) {
    const double g = (double)K / WGL_BLK_K;
    if ((double)NL * (double)M * g < 2147483648.0 &&
        (double)lvls * (double)N * g < 2147483648.0 &&
        (double)lvls * (double)K * 128.0 * 128.0 < 2147483648.0) {
      int kp = 1;
      const bool deepk_tma =
          (K >= 12288 && K <= 24576) && M >= 1024;
      if (K >= 12288 && !deepk_tma) kp = 0;
      const long long kk = K, nn = N;
      if (M >= 2048 && K < 12288 && (kk >= 2 * nn || nn >= 2 * kk) &&
          (kk >= 2048 && nn >= 2048))
        kp = 2;
      if (kp >= 1 &&
          (M >= 4096 || deepk_tma)) {
        if (gemm_s8limb_wgmma_tma_try(
                A, B, cconst, C, bias, res, M, K, N, lvls, log2_div, Mhalf,
                ts1_seed, ts1_seed_dev,
                ts1_seed_off, kp, stream))
          return true;
      }
    }
  }
  bool ran = false;
  MASKEDML_MASK_DISPATCH(
      (ran = gemm_s8limb_wgmma_try_rng<RNGSEL>(
           A, B, cconst, C, bias, res, M, K, N, NL, lvls, log2_div, Mhalf,
           stream, ts1_seed, ts1_seed_dev, ts1_seed_off)));
  return ran;
}

void gemm_s8limb_wgmma_tma_set_root(const unsigned int* rk);
void gemm_s8limb_wgmma_sk_set_root(const unsigned int* rk);
void gemm_s8limb_wgmma_chacha_set_root(const unsigned int* rk);
void gemm_s8limb_wgmma_aes4k_set_root(const unsigned int* rk);

void maskedml_aes_set_root(const unsigned int* rk) {
  MASKEDML_AES_ROOT_INSTALL(rk);
  gemm_s8limb_wgmma_tma_set_root(rk);
  gemm_s8limb_wgmma_sk_set_root(rk);
  gemm_s8limb_wgmma_chacha_set_root(rk);
  gemm_s8limb_wgmma_aes4k_set_root(rk);
}
