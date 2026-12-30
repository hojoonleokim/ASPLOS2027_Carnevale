#include "aes_root.h"

#include "gemm_int.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

int dlin_tc_launch(const int8_t *A, const int8_t *B,
                   GemmS8LimbExactParams p, cudaStream_t stream);
int dlin_direct_lv2_launch(const int64_t *A_i64, const int8_t *B,
                           const int64_t *cconst, int64_t *C,
                           const int64_t *bias, const int64_t *res, int K,
                           int N, int log2_div, unsigned long long seed_ts,
                           const long long *sd, long long sbase,
                           cudaStream_t stream);
int dlin_tc_lv3_launch(const int64_t *A_i64, const int8_t *A_i8,
                       const int8_t *B, const int64_t *cconst, int64_t *C,
                       const int64_t *bias, const int64_t *res,
                       const int64_t *cmap, int n_valid, long long ldc, int K,
                       int N, int NL, int log2_div, int do_ts,
                       unsigned long long seed_ts, const long long *sd,
                       long long sbase, cudaStream_t stream);
size_t dlin_scratch_capacity();

static const int64_t *opt_i64_ptr(const c10::optional<torch::Tensor> &t,
                                  int64_t expect_numel, const char *name) {
  if (!t.has_value() || t->numel() == 0)
    return nullptr;
  TORCH_CHECK(t->is_cuda() && t->dtype() == torch::kInt64 &&
                  t->is_contiguous() && t->numel() == expect_numel,
              name, ": empty or contiguous CUDA int64 with ", expect_numel,
              " elements");
  return t->data_ptr<int64_t>();
}

static const long long *seed_dev_of(const c10::optional<torch::Tensor> &ds,
                                    const torch::Tensor &ref, int64_t off) {
  if (!ds.has_value())
    return nullptr;
  const auto &sb = *ds;
  TORCH_CHECK(sb.dtype() == torch::kInt64 && sb.is_cuda() && sb.is_contiguous(),
              "device_seeds must be a contiguous CUDA int64 tensor");
  TORCH_CHECK(sb.device() == ref.device(),
              "device_seeds must be on the output's device");
  TORCH_CHECK(off >= 0 && off < sb.numel(),
              "seed_offset is outside device_seeds");
  return reinterpret_cast<const long long *>(sb.data_ptr<int64_t>());
}

static bool dlin_nl_ok(int64_t NL) {
  return NL == 2 || NL == 3 || NL == 4 || NL == 8;
}

static bool dlin_shape_ok(const torch::Tensor &A, const torch::Tensor &B,
                          int64_t M, int64_t K, int64_t N, int64_t NL,
                          int64_t LVLS, int64_t log2_div, int64_t Mhalf) {
  if (M != 2 || !dlin_nl_ok(NL) || LVLS != 2)
    return false;
  if (K <= 0 || N <= 0 || K % 128 != 0 || N % 8 != 0)
    return false;
  if (A.size(0) != NL * M || A.size(1) != K)
    return false;
  if (B.size(0) != LVLS * N || B.size(1) != K)
    return false;
  if (((uintptr_t)A.data_ptr<int8_t>() & 15) != 0 ||
      ((uintptr_t)B.data_ptr<int8_t>() & 15) != 0)
    return false;
  if (log2_div < 0 || log2_div > 62)
    return false;
  if (log2_div > 0 && !(Mhalf > 0 && 2 * Mhalf == M))
    return false;
  return true;
}

int64_t dlin_tc_exact_ts1(
    torch::Tensor A, torch::Tensor B, torch::Tensor cconst, torch::Tensor C,
    torch::Tensor bias, torch::Tensor res, int64_t M, int64_t K, int64_t N,
    int64_t NL, int64_t LVLS, int64_t log2_div, int64_t Mhalf, int64_t seed,
    c10::optional<torch::Tensor> device_seeds = c10::nullopt,
    int64_t seed_offset = 0) {
  TORCH_CHECK(A.is_cuda() && A.dtype() == torch::kInt8 && A.is_contiguous() &&
                  A.dim() == 2,
              "A: contiguous CUDA int8 [NL*M, K]");
  TORCH_CHECK(B.is_cuda() && B.dtype() == torch::kInt8 && B.is_contiguous() &&
                  B.dim() == 2,
              "B: contiguous CUDA int8 [LVLS*N, K]");
  TORCH_CHECK(cconst.is_cuda() && cconst.dtype() == torch::kInt64 &&
                  cconst.is_contiguous() && cconst.numel() == N,
              "cconst: CUDA int64 [N]");
  TORCH_CHECK(C.is_cuda() && C.dtype() == torch::kInt64 && C.is_contiguous() &&
                  C.dim() == 2 && C.size(0) == M && C.size(1) == N,
              "C: CUDA int64 [M, N]");
  TORCH_CHECK(
      bias.dtype() == torch::kInt64 &&
          (bias.numel() == 0 ||
           (bias.is_cuda() && bias.is_contiguous() && bias.numel() == N)),
      "bias: empty or CUDA int64 [N]");
  TORCH_CHECK(res.dtype() == torch::kInt64 &&
                  (res.numel() == 0 || (res.is_cuda() && res.is_contiguous() &&
                                        res.numel() == M * N)),
              "res: empty or CUDA int64 [M, N]");
  if (!dlin_shape_ok(A, B, M, K, N, NL, LVLS, log2_div, Mhalf))
    return 0;
  const c10::cuda::CUDAGuard guard(C.device());
  const long long *sdev = seed_dev_of(device_seeds, C, seed_offset);
  GemmS8LimbExactParams p{A.data_ptr<int8_t>(),
                          B.data_ptr<int8_t>(),
                          cconst.data_ptr<int64_t>(),
                          C.data_ptr<int64_t>(),
                          (int)M,
                          (int)K,
                          (int)N,
                          (int)NL,
                          (int)LVLS,
                          (int)log2_div,
                          bias.numel() ? bias.data_ptr<int64_t>() : nullptr,
                          (int)Mhalf,
                          res.numel() ? res.data_ptr<int64_t>() : nullptr,
                          nullptr,
                          nullptr,
                          0,
                          0,
                          0,
                          0};
  p.ts1_seed_dev = sdev;
  p.ts1_seed_off = (long long)seed_offset;
  p.a_perm = 0;
  if (log2_div > 0) {
    p.ts1_seed = (unsigned long long)seed;
    p.ts1_pair = 1;
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  const int rc = dlin_tc_launch(A.data_ptr<int8_t>(), B.data_ptr<int8_t>(),
                                p, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  TORCH_CHECK(rc != -1,
              "dlin_tc_exact_ts1: the split-K scratch would be allocated under "
              "CUDA-graph capture (capacity ",
              dlin_scratch_capacity(), " elems < ", M * N,
              "); run one decode step eagerly before capturing");
  return (int64_t)rc;
}

static bool dlin_direct(
    torch::Tensor A_i64, torch::Tensor B, torch::Tensor cc, torch::Tensor C,
    c10::optional<torch::Tensor> bias = c10::nullopt,
    c10::optional<torch::Tensor> res = c10::nullopt, int64_t K = 0,
    int64_t N = 0, int64_t log2_div = 0, int64_t seed_ts = 0,
    c10::optional<torch::Tensor> device_seeds = c10::nullopt,
    int64_t seed_offset = 0) {
  TORCH_CHECK(A_i64.is_cuda() && A_i64.dtype() == torch::kInt64 &&
                  A_i64.is_contiguous() && A_i64.dim() == 2 &&
                  A_i64.size(0) == 2 && A_i64.size(1) == K,
              "A_i64: contiguous CUDA int64 [2, K]");
  TORCH_CHECK(B.is_cuda() && B.dtype() == torch::kInt8 && B.is_contiguous() &&
                  B.dim() == 2 && B.size(0) == 2 * N && B.size(1) == K,
              "B: contiguous CUDA int8 [2*N, K]");
  TORCH_CHECK(cc.is_cuda() && cc.dtype() == torch::kInt64 &&
                  cc.is_contiguous() && cc.numel() == N,
              "cc: contiguous CUDA int64 [N]");
  TORCH_CHECK(C.is_cuda() && C.dtype() == torch::kInt64 && C.is_contiguous() &&
                  C.dim() == 2 && C.size(0) == 2 && C.size(1) == N,
              "C: contiguous CUDA int64 [2, N]");
  const c10::cuda::CUDAGuard guard(C.device());
  const long long *sdev = seed_dev_of(device_seeds, C, seed_offset);
  if (log2_div > 0 && seed_ts == 0 && sdev == nullptr)
    return false;
  const int64_t *bptr = opt_i64_ptr(bias, N, "bias");
  const int64_t *rptr = opt_i64_ptr(res, 2 * N, "res");
  auto stream = at::cuda::getCurrentCUDAStream();
  const int rc = dlin_direct_lv2_launch(
      A_i64.data_ptr<int64_t>(), B.data_ptr<int8_t>(), cc.data_ptr<int64_t>(),
      C.data_ptr<int64_t>(), bptr, rptr, (int)K, (int)N, (int)log2_div,
      (unsigned long long)seed_ts, sdev, (long long)seed_offset, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  TORCH_CHECK(rc != -1,
              "dlin_direct: the split-K scratch would be allocated under "
              "CUDA-graph capture (capacity ",
              dlin_scratch_capacity(), " elems < ", 2 * N,
              "); run one decode step eagerly before capturing");
  return rc == 1;
}

static int64_t dlin_tc_lv3_exact_ts1(
    torch::Tensor A, torch::Tensor B, torch::Tensor cconst, torch::Tensor C,
    c10::optional<torch::Tensor> bias, c10::optional<torch::Tensor> res,
    int64_t M, int64_t K, int64_t N, int64_t NL, int64_t LVLS, int64_t log2_div,
    int64_t Mhalf, int64_t seed,
    c10::optional<torch::Tensor> device_seeds = c10::nullopt,
    int64_t seed_offset = 0) {
  if (M != 2 || !dlin_nl_ok(NL) || LVLS != 3 || K <= 0 || N <= 0 ||
      (K & 127) != 0)
    return 0;
  if (log2_div < 0 || log2_div > 62)
    return 0;
  TORCH_CHECK(A.is_cuda() && A.is_contiguous() && A.dim() == 2 &&
                  (A.dtype() == torch::kInt64 || A.dtype() == torch::kInt8),
              "A: contiguous CUDA int64 [2, K] or int8 [NL*2, K]");
  TORCH_CHECK(B.is_cuda() && B.dtype() == torch::kInt8 && B.is_contiguous() &&
                  B.dim() == 2,
              "B: contiguous CUDA int8 [3*N, K]");
  if (B.size(0) != 3 * N || B.size(1) != K)
    return 0;
  const int64_t *a64 = nullptr;
  const int8_t *a8 = nullptr;
  if (A.dtype() == torch::kInt64) {
    if (NL != 8 || A.size(0) != 2 || A.size(1) != K)
      return 0;
    a64 = A.data_ptr<int64_t>();
  } else {
    if (A.size(0) != NL * 2 || A.size(1) != K)
      return 0;
    a8 = A.data_ptr<int8_t>();
  }
  TORCH_CHECK(cconst.is_cuda() && cconst.dtype() == torch::kInt64 &&
                  cconst.is_contiguous() && cconst.numel() == N,
              "cconst: CUDA int64 [N]");
  TORCH_CHECK(C.is_cuda() && C.dtype() == torch::kInt64 && C.is_contiguous() &&
                  C.dim() == 2 && C.size(0) == 2 && C.size(1) == N,
              "C: CUDA int64 [2, N]");
  const c10::cuda::CUDAGuard guard(C.device());
  const long long *sdev = seed_dev_of(device_seeds, C, seed_offset);
  const int do_ts =
      (log2_div > 0 && Mhalf == 1 && (seed != 0 || sdev != nullptr)) ? 1 : 0;
  if (log2_div > 0 && !do_ts)
    return 0;
  const int64_t *bptr = opt_i64_ptr(bias, N, "bias");
  const int64_t *rptr = opt_i64_ptr(res, 2 * N, "res");
  auto stream = at::cuda::getCurrentCUDAStream();
  const int rc = dlin_tc_lv3_launch(
      a64, a8, B.data_ptr<int8_t>(), cconst.data_ptr<int64_t>(),
      C.data_ptr<int64_t>(), bptr, rptr, nullptr, (int)N, (long long)N, (int)K,
      (int)N, (int)NL, (int)log2_div, do_ts, (unsigned long long)seed, sdev,
      (long long)seed_offset, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  TORCH_CHECK(rc != -1,
              "dlin_tc_lv3_exact_ts1: the split-K scratch would be allocated "
              "under CUDA-graph capture (capacity ",
              dlin_scratch_capacity(), " elems < ", 2 * N,
              "); run one decode step eagerly before capturing");
  return (int64_t)rc;
}

static bool dlin_tc_lv3_scatter_ts1(
    torch::Tensor A, torch::Tensor B, torch::Tensor cconst, torch::Tensor C,
    c10::optional<torch::Tensor> bias, c10::optional<torch::Tensor> res,
    torch::Tensor cmap, int64_t n_valid, int64_t M, int64_t K, int64_t N_pad,
    int64_t full_N, int64_t NL, int64_t LVLS, int64_t log2_div, int64_t Mhalf,
    int64_t seed, c10::optional<torch::Tensor> device_seeds = c10::nullopt,
    int64_t seed_offset = 0) {
  if (M != 2 || !dlin_nl_ok(NL) || LVLS != 3 || K <= 0 || N_pad <= 0 ||
      n_valid <= 0 || n_valid > N_pad || full_N < n_valid || (K & 127) != 0)
    return false;
  if (log2_div < 0 || log2_div > 62)
    return false;
  TORCH_CHECK(A.is_cuda() && A.is_contiguous() && A.dim() == 2 &&
                  (A.dtype() == torch::kInt64 || A.dtype() == torch::kInt8),
              "A: contiguous CUDA int64 [2, K] or int8 [NL*2, K]");
  TORCH_CHECK(B.is_cuda() && B.dtype() == torch::kInt8 && B.is_contiguous() &&
                  B.dim() == 2,
              "B: contiguous CUDA int8 [3*N_pad, K]");
  if (B.size(0) != 3 * N_pad || B.size(1) != K)
    return false;
  const int64_t *a64 = nullptr;
  const int8_t *a8 = nullptr;
  if (A.dtype() == torch::kInt64) {
    if (NL != 8 || A.size(0) != 2 || A.size(1) != K)
      return false;
    a64 = A.data_ptr<int64_t>();
  } else {
    if (A.size(0) != NL * 2 || A.size(1) != K)
      return false;
    a8 = A.data_ptr<int8_t>();
  }
  TORCH_CHECK(cconst.is_cuda() && cconst.dtype() == torch::kInt64 &&
                  cconst.is_contiguous() && cconst.numel() == N_pad,
              "cconst: CUDA int64 [N_pad]");
  TORCH_CHECK(C.is_cuda() && C.dtype() == torch::kInt64 && C.is_contiguous() &&
                  C.dim() == 2 && C.size(0) == 2 && C.size(1) == full_N,
              "C: CUDA int64 [2, full_N]");
  TORCH_CHECK(cmap.is_cuda() && cmap.dtype() == torch::kInt64 &&
                  cmap.is_contiguous() && cmap.numel() >= n_valid,
              "cmap: contiguous CUDA int64 [>= n_valid]");
  const c10::cuda::CUDAGuard guard(C.device());
  const long long *sdev = seed_dev_of(device_seeds, C, seed_offset);
  const int do_ts =
      (log2_div > 0 && Mhalf == 1 && (seed != 0 || sdev != nullptr)) ? 1 : 0;
  if (log2_div > 0 && !do_ts)
    return false;
  const int64_t *bptr = opt_i64_ptr(bias, full_N, "bias");
  const int64_t *rptr = opt_i64_ptr(res, 2 * full_N, "res");
  auto stream = at::cuda::getCurrentCUDAStream();
  const int rc = dlin_tc_lv3_launch(
      a64, a8, B.data_ptr<int8_t>(), cconst.data_ptr<int64_t>(),
      C.data_ptr<int64_t>(), bptr, rptr, cmap.data_ptr<int64_t>(), (int)n_valid,
      (long long)full_N, (int)K, (int)N_pad, (int)NL, (int)log2_div, do_ts,
      (unsigned long long)seed, sdev, (long long)seed_offset, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  TORCH_CHECK(rc != -1,
              "dlin_tc_lv3_scatter_ts1: the split-K scratch would be allocated "
              "under CUDA-graph capture (capacity ",
              dlin_scratch_capacity(), " elems < ", 2 * N_pad,
              "); run one decode step eagerly before capturing");
  return rc == 1;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  MASKEDML_AES_ROOT_PYBIND(m);
  m.def("dlin_tc_exact_ts1", &dlin_tc_exact_ts1,
        "linear layer with two limb levels (0: not supported)", py::arg("A"),
        py::arg("B"), py::arg("cconst"), py::arg("C"), py::arg("bias"),
        py::arg("res"), py::arg("M"), py::arg("K"), py::arg("N"), py::arg("NL"),
        py::arg("LVLS"), py::arg("log2_div"), py::arg("Mhalf"), py::arg("seed"),
        py::arg("device_seeds") = py::none(), py::arg("seed_offset") = 0);
  m.def("dlin_direct", &dlin_direct,
        "linear layer with two limb levels, limb split in the kernel",
        py::arg("A_i64"), py::arg("B"), py::arg("cc"), py::arg("C"),
        py::arg("bias"), py::arg("res"), py::arg("K"),
        py::arg("N"), py::arg("log2_div"), py::arg("seed_ts"),
        py::arg("device_seeds") = py::none(), py::arg("seed_offset") = 0);
  m.def("dlin_tc_lv3_exact_ts1", &dlin_tc_lv3_exact_ts1,
        "linear layer with three limb levels",
        py::arg("A"), py::arg("B"), py::arg("cconst"), py::arg("C"),
        py::arg("bias"), py::arg("res"), py::arg("M"),
        py::arg("K"), py::arg("N"), py::arg("NL"), py::arg("LVLS"),
        py::arg("log2_div"), py::arg("Mhalf"), py::arg("seed"),
        py::arg("device_seeds") = py::none(), py::arg("seed_offset") = 0);
  m.def("dlin_tc_lv3_scatter_ts1", &dlin_tc_lv3_scatter_ts1,
        "third limb level of single columns",
        py::arg("A"), py::arg("B"), py::arg("cconst"), py::arg("C"),
        py::arg("bias"), py::arg("res"),
        py::arg("cmap"), py::arg("n_valid"), py::arg("M"), py::arg("K"),
        py::arg("N_pad"), py::arg("full_N"), py::arg("NL"), py::arg("LVLS"),
        py::arg("log2_div"), py::arg("Mhalf"), py::arg("seed"),
        py::arg("device_seeds") = py::none(), py::arg("seed_offset") = 0);
}
