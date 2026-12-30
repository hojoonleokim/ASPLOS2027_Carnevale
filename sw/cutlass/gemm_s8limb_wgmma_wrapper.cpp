#include "aes_root.h"

#include <torch/extension.h>
#include <optional>

#include <cstdint>

#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

bool gemm_s8limb_wgmma_try(
    const int8_t *A, const int8_t *B, const int64_t *cconst, int64_t *C,
    const int64_t *bias, const int64_t *res, int M, int K, int N, int NL,
    int lvls, int log2_div, int Mhalf, cudaStream_t stream,
    unsigned long long ts1_seed = 0,
    const long long *ts1_seed_dev = nullptr, long long ts1_seed_off = 0);

bool gemm_s8limb_exact_sk_wgmma_launch(
    const int8_t *A, const int8_t *B, const int64_t *cconst, int64_t *C,
    const int64_t *bias, const int64_t *res,
    int M, int K, int N, int NL, int lvls, int log2_div, int Mhalf,
    unsigned long long ts1_seed,
    const long long *ts1_seed_dev, long long ts1_seed_off,
    const int64_t *cmap, int n_valid, long long ldc,
    cudaStream_t stream);

static bool wg_is_hopper() {
  static const bool c = [] {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                               dev) != cudaSuccess)
      return false;
    return major == 9;
  }();
  return c;
}

static inline bool wg_i8_ok(const torch::Tensor& t, int64_t rows,
                            int64_t cols) {
  return t.is_cuda() && t.scalar_type() == torch::kChar && t.dim() == 2 &&
         t.is_contiguous() && t.size(0) == rows && t.size(1) == cols &&
         ((uintptr_t)t.data_ptr() % 16) == 0;
}

static inline bool wg_i64_ok(const torch::Tensor& t, int64_t n) {
  return t.is_cuda() && t.scalar_type() == torch::kLong && t.is_contiguous() &&
         t.numel() == n;
}

int64_t matmul_s8limb_exact_wg_ts1(
    torch::Tensor A, torch::Tensor B, torch::Tensor cconst, torch::Tensor out,
    torch::Tensor bias, torch::Tensor res, int64_t M, int64_t K, int64_t N,
    int64_t NL, int64_t lvls, int64_t log2_div, int64_t Mhalf, int64_t ts1_seed,
    int64_t a_perm, std::optional<torch::Tensor> ts1_seed_dev_opt,
    int64_t ts1_seed_off) {
  if (!wg_is_hopper())
    return 0;
  if (M <= 0 || K <= 0 || N <= 0)
    return 0;
  if (M > INT32_MAX || K > INT32_MAX || N > INT32_MAX)
    return 0;
  if (NL != 8 || (lvls != 2 && lvls != 3))
    return 0;
  if (log2_div <= 0 || log2_div > 62)
    return 0;
  if (!a_perm || (M % 16) != 0 || Mhalf * 2 != M)
    return 0;
  if (!wg_i8_ok(A, NL * M, K))
    return 0;
  if (!wg_i8_ok(B, lvls * N, K))
    return 0;
  if (!wg_i64_ok(cconst, N))
    return 0;
  if (!wg_i64_ok(out, M * N) || out.dim() != 2 || out.size(0) != M)
    return 0;
  const bool has_bias = bias.numel() != 0;
  const bool has_res = res.numel() != 0;
  if (has_bias && !wg_i64_ok(bias, N))
    return 0;
  if (has_res && !wg_i64_ok(res, M * N))
    return 0;
  const torch::Tensor sd =
      ts1_seed_dev_opt.has_value() ? *ts1_seed_dev_opt : torch::Tensor();
  const bool has_sd = sd.defined() && sd.numel() != 0;
  if (has_sd &&
      !(sd.device() == out.device() && sd.scalar_type() == torch::kLong && sd.is_contiguous() &&
        ts1_seed_off >= 0 && ts1_seed_off < sd.numel()))
    return 0;
  const bool ok = gemm_s8limb_wgmma_try(
      A.data_ptr<int8_t>(), B.data_ptr<int8_t>(), cconst.data_ptr<int64_t>(),
      out.data_ptr<int64_t>(), has_bias ? bias.data_ptr<int64_t>() : nullptr,
      has_res ? res.data_ptr<int64_t>() : nullptr, (int)M, (int)K, (int)N,
      (int)NL, (int)lvls, (int)log2_div, (int)Mhalf,
      c10::cuda::getCurrentCUDAStream(), (unsigned long long)ts1_seed,
      has_sd ? reinterpret_cast<const long long *>(sd.data_ptr<int64_t>())
             : nullptr,
      (long long)ts1_seed_off);
  return ok ? 1 : 0;
}

int64_t matmul_s8limb_exact_sk_wg(
    torch::Tensor A, torch::Tensor B, torch::Tensor cconst, torch::Tensor out,
    torch::Tensor bias, torch::Tensor res, int64_t M, int64_t K, int64_t N,
    int64_t NL, int64_t lvls, int64_t log2_div, int64_t Mhalf,
    int64_t ts1_seed, int64_t a_perm,
    std::optional<torch::Tensor> ts1_seed_dev_opt, int64_t ts1_seed_off) {
  if (!wg_is_hopper()) return 0;
  if (M <= 0 || K <= 0 || N <= 0) return 0;
  if (M > INT32_MAX || K > INT32_MAX || N > INT32_MAX) return 0;
  if (NL != 8 || (lvls != 2 && lvls != 3)) return 0;
  if ((K % 64) != 0) return 0;
  if (log2_div < 1 || log2_div > 62) return 0;
  if (!wg_i8_ok(A, NL * M, K)) return 0;
  if (!wg_i8_ok(B, lvls * N, K)) return 0;
  if (!wg_i64_ok(cconst, N)) return 0;
  if (!wg_i64_ok(out, M * N) || out.dim() != 2 || out.size(0) != M) return 0;
  const bool has_bias = bias.numel() != 0;
  const bool has_res = res.numel() != 0;
  if (has_bias && !wg_i64_ok(bias, N)) return 0;
  if (has_res && !wg_i64_ok(res, M * N)) return 0;
  const torch::Tensor sd =
      ts1_seed_dev_opt.has_value() ? *ts1_seed_dev_opt : torch::Tensor();
  const bool has_sd = sd.defined() && sd.numel() != 0;
  if (has_sd &&
      !(sd.device() == out.device() && sd.scalar_type() == torch::kLong && sd.is_contiguous() &&
        ts1_seed_off >= 0 && ts1_seed_off < sd.numel()))
    return 0;
  if (a_perm || !(ts1_seed != 0 || has_sd) || (M & 1) != 0 || Mhalf * 2 != M) return 0;
  const bool ok = gemm_s8limb_exact_sk_wgmma_launch(
      A.data_ptr<int8_t>(), B.data_ptr<int8_t>(), cconst.data_ptr<int64_t>(),
      out.data_ptr<int64_t>(),
      has_bias ? bias.data_ptr<int64_t>() : nullptr,
      has_res ? res.data_ptr<int64_t>() : nullptr,
      (int)M, (int)K, (int)N, (int)NL, (int)lvls, (int)log2_div, (int)Mhalf,
      (unsigned long long)ts1_seed,
      has_sd ? reinterpret_cast<const long long *>(sd.data_ptr<int64_t>())
             : nullptr,
      (long long)ts1_seed_off,
      nullptr, 0, 0, c10::cuda::getCurrentCUDAStream());
  return ok ? 1 : 0;
}

int64_t matmul_s8limb_exact_sk_wg_scatter(
    torch::Tensor A, torch::Tensor B, torch::Tensor cconst, torch::Tensor out,
    torch::Tensor bias, torch::Tensor res, torch::Tensor cmap, int64_t n_valid,
    int64_t M, int64_t K, int64_t N, int64_t ldc, int64_t NL, int64_t lvls,
    int64_t log2_div, int64_t Mhalf, int64_t ts1_seed,
    std::optional<torch::Tensor> ts1_seed_dev_opt, int64_t ts1_seed_off) {
  if (!wg_is_hopper()) return 0;
  if (M <= 0 || K <= 0 || N <= 0 || ldc <= 0) return 0;
  if (M > INT32_MAX || K > INT32_MAX || N > INT32_MAX) return 0;
  if (NL != 8 || (lvls != 2 && lvls != 3)) return 0;
  if ((K % 64) != 0) return 0;
  if (log2_div < 1 || log2_div > 62) return 0;
  if (n_valid <= 0 || n_valid > N || ldc < n_valid) return 0;
  if (!wg_i8_ok(A, NL * M, K)) return 0;
  if (!wg_i8_ok(B, lvls * N, K)) return 0;
  if (!wg_i64_ok(cconst, N)) return 0;
  if (!wg_i64_ok(cmap, N)) return 0;
  if (!wg_i64_ok(out, M * ldc) || out.dim() != 2 || out.size(0) != M ||
      out.size(1) != ldc)
    return 0;
  const bool has_bias = bias.numel() != 0;
  const bool has_res = res.numel() != 0;
  if (has_bias && !wg_i64_ok(bias, ldc)) return 0;
  if (has_res && !wg_i64_ok(res, M * ldc)) return 0;
  const torch::Tensor sd =
      ts1_seed_dev_opt.has_value() ? *ts1_seed_dev_opt : torch::Tensor();
  const bool has_sd = sd.defined() && sd.numel() != 0;
  if (has_sd &&
      !(sd.device() == out.device() && sd.scalar_type() == torch::kLong && sd.is_contiguous() &&
        ts1_seed_off >= 0 && ts1_seed_off < sd.numel()))
    return 0;
  if (!(ts1_seed != 0 || has_sd) || (M & 1) != 0 || Mhalf * 2 != M) return 0;
  const bool ok = gemm_s8limb_exact_sk_wgmma_launch(
      A.data_ptr<int8_t>(), B.data_ptr<int8_t>(), cconst.data_ptr<int64_t>(),
      out.data_ptr<int64_t>(),
      has_bias ? bias.data_ptr<int64_t>() : nullptr,
      has_res ? res.data_ptr<int64_t>() : nullptr,
      (int)M, (int)K, (int)N, (int)NL, (int)lvls, (int)log2_div, (int)Mhalf,
      (unsigned long long)ts1_seed,
      has_sd ? reinterpret_cast<const long long *>(sd.data_ptr<int64_t>())
             : nullptr,
      (long long)ts1_seed_off,
      cmap.data_ptr<int64_t>(), (int)n_valid, (long long)ldc,
      c10::cuda::getCurrentCUDAStream());
  return ok ? 1 : 0;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  MASKEDML_AES_ROOT_PYBIND(m);
  m.def("matmul_s8limb_exact_wg_ts1", &matmul_s8limb_exact_wg_ts1,
        "GEMM with truncation (0: not supported)",
        py::arg("A"), py::arg("B"), py::arg("cconst"), py::arg("out"),
        py::arg("bias"), py::arg("res"), py::arg("M"), py::arg("K"),
        py::arg("N"), py::arg("NL"), py::arg("lvls"), py::arg("log2_div"),
        py::arg("Mhalf"), py::arg("ts1_seed"), py::arg("a_perm") = 1,
        py::arg("ts1_seed_dev") = py::none(), py::arg("ts1_seed_off") = 0);
  m.def("matmul_s8limb_exact_sk_wg", &matmul_s8limb_exact_sk_wg,
        "GEMM divided among several thread blocks (0: not supported)",
        py::arg("A"), py::arg("B"), py::arg("cconst"), py::arg("out"),
        py::arg("bias"), py::arg("res"), py::arg("M"), py::arg("K"),
        py::arg("N"), py::arg("NL"), py::arg("lvls"), py::arg("log2_div"),
        py::arg("Mhalf") = 0, py::arg("ts1_seed") = 0, py::arg("a_perm") = 0,
        py::arg("ts1_seed_dev") = py::none(), py::arg("ts1_seed_off") = 0);
  m.def("matmul_s8limb_exact_sk_wg_scatter", &matmul_s8limb_exact_sk_wg_scatter,
        "the same for the third limb level of single columns",
        py::arg("A"), py::arg("B"), py::arg("cconst"), py::arg("out"),
        py::arg("bias"), py::arg("res"), py::arg("cmap"), py::arg("n_valid"),
        py::arg("M"), py::arg("K"), py::arg("N"), py::arg("ldc"),
        py::arg("NL"), py::arg("lvls"), py::arg("log2_div"),
        py::arg("Mhalf") = 0, py::arg("ts1_seed") = 0,
        py::arg("ts1_seed_dev") = py::none(), py::arg("ts1_seed_off") = 0);
}
