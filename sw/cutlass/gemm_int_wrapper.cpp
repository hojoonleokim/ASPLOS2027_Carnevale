#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include "gemm_int.h"
#include "aes_root.h"

bool matmul64_nodiv(torch::Tensor &A, torch::Tensor &B, torch::Tensor &C,
                    int M, int K, int N)
{
    TORCH_CHECK(A.is_cuda() && B.is_cuda() && C.is_cuda() && B.dim() == 2, "matmul64_nodiv expects CUDA tensors");
    bool isRowMajor = (B.strides()[1] == 1);
    return cutlass_gemm64(A.data_ptr<int64_t>(), B.data_ptr<int64_t>(),
                          C.data_ptr<int64_t>(), M, K, N, isRowMajor);
}

// Batched GEMM of 64-bit integers, row-major
void matmul64_strided(torch::Tensor &A, torch::Tensor &B, torch::Tensor &C,
                      int M, int K, int N, int lda, int ldb, int ldc,
                      int64_t bsA, int64_t bsB, int64_t bsC, int batch)
{
    TORCH_CHECK(A.is_cuda() && B.is_cuda() && C.is_cuda(), "matmul64_strided expects CUDA tensors");
    cutlass_gemm64_strided(A.data_ptr<int64_t>(), B.data_ptr<int64_t>(), C.data_ptr<int64_t>(),
                           M, K, N, lda, ldb, ldc, bsA, bsB, bsC, batch);
}

static inline int s8_akcat(const torch::Tensor &A, int M) {
    TORCH_CHECK(A.is_cuda() && A.dim() == 2, "the limbs of A must be a 2D CUDA tensor");
    return A.size(0) == M ? 1 : 0;
}
static inline int s8_bkcat(const torch::Tensor &B, int N) {
    TORCH_CHECK(B.is_cuda() && B.dim() == 2, "the limbs of B must be a 2D CUDA tensor");
    return B.size(0) == N ? 1 : 0;
}

void matmul_s8limb_exact(torch::Tensor &A, torch::Tensor &B,
                         torch::Tensor &cconst, torch::Tensor &C,
                         int M, int K, int N, int NL, int LVLS, int log2_div)
{
    const int akcat = s8_akcat(A, M), bkcat = s8_bkcat(B, N);
    cutlass_gemm_s8limb_exact(A.data_ptr<int8_t>(),
                              B.data_ptr<int8_t>(),
                              cconst.data_ptr<int64_t>(),
                              C.data_ptr<int64_t>(),
                              M,
                              K,
                              N,
                              NL,
                              LVLS,
                              log2_div,
                              nullptr,
                              0,
                              nullptr,
                              akcat, bkcat);
}

static const long long *s8_seed_dev(
        const c10::optional<torch::Tensor> &device_seeds,
        const torch::Tensor &ref, int64_t seed_offset) {
    if (!device_seeds.has_value()) return nullptr;
    const auto &sb = *device_seeds;
    TORCH_CHECK(sb.dtype() == torch::kInt64 && sb.is_cuda() && sb.is_contiguous(),
                "device_seeds must be a contiguous CUDA int64 tensor");
    TORCH_CHECK(sb.device() == ref.device(),
                "device_seeds must be on the same CUDA device as the output");
    TORCH_CHECK(seed_offset >= 0 && seed_offset < sb.numel(),
                "seed_offset is outside device_seeds");
    return reinterpret_cast<const long long *>(sb.data_ptr<int64_t>());
}

bool matmul_s8limb_exact_bias_res_ts1(torch::Tensor &A, torch::Tensor &B,
                                      torch::Tensor &cconst, torch::Tensor &C,
                                      torch::Tensor &bias, torch::Tensor &res,
                                      int M, int K, int N, int NL, int LVLS,
                                      int log2_div, int Mhalf, int64_t seed,
                                      bool a_perm = false,
                                      c10::optional<torch::Tensor> device_seeds
                                          = c10::nullopt,
                                      int64_t seed_offset = 0)
{
    const int akcat = s8_akcat(A, M), bkcat = s8_bkcat(B, N);
    const long long *sdev = s8_seed_dev(device_seeds, C, seed_offset);
    int fused = 0;
    cutlass_gemm_s8limb_exact(A.data_ptr<int8_t>(), B.data_ptr<int8_t>(),
                              cconst.data_ptr<int64_t>(), C.data_ptr<int64_t>(),
                              M, K, N, NL, LVLS, log2_div,
                              bias.numel() ? bias.data_ptr<int64_t>() : nullptr,
                              Mhalf,
                              res.numel() ? res.data_ptr<int64_t>() : nullptr,
                              akcat, bkcat,
                              (unsigned long long)seed, &fused, a_perm ? 1 : 0,
                              sdev, (long long)seed_offset);
    return fused != 0;
}

bool matmul_s8limb_exact_bias_ts1(torch::Tensor &A, torch::Tensor &B,
                                  torch::Tensor &cconst, torch::Tensor &C,
                                  torch::Tensor &bias,
                                  int M, int K, int N, int NL, int LVLS,
                                  int log2_div, int Mhalf, int64_t seed,
                                  bool a_perm = false,
                                  c10::optional<torch::Tensor> device_seeds
                                      = c10::nullopt,
                                  int64_t seed_offset = 0)
{
    const int akcat = s8_akcat(A, M), bkcat = s8_bkcat(B, N);
    const long long *sdev = s8_seed_dev(device_seeds, C, seed_offset);
    int fused = 0;
    cutlass_gemm_s8limb_exact(A.data_ptr<int8_t>(), B.data_ptr<int8_t>(),
                              cconst.data_ptr<int64_t>(), C.data_ptr<int64_t>(),
                              M, K, N, NL, LVLS, log2_div,
                              bias.numel() ? bias.data_ptr<int64_t>() : nullptr,
                              Mhalf, nullptr, akcat, bkcat,
                              (unsigned long long)seed, &fused, a_perm ? 1 : 0,
                              sdev, (long long)seed_offset);
    return fused != 0;
}

void matmul_s8limb_exact_bias_res(torch::Tensor &A, torch::Tensor &B,
                                  torch::Tensor &cconst, torch::Tensor &C,
                                  torch::Tensor &bias, torch::Tensor &res,
                                  int M, int K, int N, int NL, int LVLS,
                                  int log2_div, int Mhalf)
{
    const int akcat = s8_akcat(A, M), bkcat = s8_bkcat(B, N);
    cutlass_gemm_s8limb_exact(A.data_ptr<int8_t>(),
                              B.data_ptr<int8_t>(),
                              cconst.data_ptr<int64_t>(),
                              C.data_ptr<int64_t>(),
                              M,
                              K,
                              N,
                              NL,
                              LVLS,
                              log2_div,
                              bias.numel() ? bias.data_ptr<int64_t>() : nullptr,
                              Mhalf,
                              res.data_ptr<int64_t>(),
                              akcat, bkcat);
}

bool matmul_s8limb_exact_scatter(torch::Tensor &A, torch::Tensor &B,
                                 torch::Tensor &cconst, torch::Tensor &C,
                                 torch::Tensor &bias, torch::Tensor &res,
                                 torch::Tensor &cmap, int n_valid,
                                 int M, int K, int N, long ldc,
                                 int NL, int LVLS, int log2_div, int Mhalf,
                                 unsigned long long ts1_seed,
                                 c10::optional<torch::Tensor> device_seeds =
                                     c10::nullopt,
                                 int64_t seed_offset = 0)
{
    const int akcat = s8_akcat(A, M), bkcat = s8_bkcat(B, N);
    const long long *sdev = s8_seed_dev(device_seeds, C, seed_offset);
    const bool done = cutlass_gemm_s8limb_exact_scatter(
        A.data_ptr<int8_t>(), B.data_ptr<int8_t>(),
        cconst.data_ptr<int64_t>(), C.data_ptr<int64_t>(),
        M, K, N, NL, LVLS, log2_div,
        bias.numel() ? bias.data_ptr<int64_t>() : nullptr, Mhalf,
        res.numel() ? res.data_ptr<int64_t>() : nullptr,
        cmap.data_ptr<int64_t>(), n_valid, (long long)ldc,
        akcat, bkcat, ts1_seed, sdev, (long long)seed_offset);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return done;
}

// Split into NL signed 8-bit limbs
void decompose_limbs(torch::Tensor &x, torch::Tensor &out, int NL)
{
    TORCH_CHECK(x.is_cuda() && out.is_cuda() && out.numel() == NL * x.numel(),
                "decompose_limbs expects CUDA tensors of NL limbs");
    int8limb_decompose(x.data_ptr<int64_t>(), out.data_ptr<int8_t>(), (long)x.numel(), NL);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void s8_set_splitk_override(int v);

static void set_s8_splitk_override(int64_t v)
{
    s8_set_splitk_override((int)v);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  MASKEDML_AES_ROOT_PYBIND(m);
  m.def("matmul64_nodiv", &matmul64_nodiv);
  m.def("matmul64_strided", &matmul64_strided);
  m.def("set_s8_splitk_override", &set_s8_splitk_override);
  m.def("matmul_s8limb_exact", &matmul_s8limb_exact);
  m.def("matmul_s8limb_exact_bias_ts1", &matmul_s8limb_exact_bias_ts1,
        py::arg("A"), py::arg("B"), py::arg("cconst"), py::arg("C"),
        py::arg("bias"), py::arg("M"), py::arg("K"), py::arg("N"),
        py::arg("NL"), py::arg("LVLS"), py::arg("log2_div"), py::arg("Mhalf"),
        py::arg("seed"), py::arg("a_perm") = false,
        py::arg("device_seeds") = py::none(), py::arg("seed_offset") = 0);
  m.def("decompose_limbs_perm", [](torch::Tensor &x, torch::Tensor &out,
                                   int64_t NL, int64_t Mhalf) {
      TORCH_CHECK(x.is_cuda() && x.dim() == 2 && out.is_cuda() && out.numel() == NL * x.numel(),
                  "decompose_limbs_perm expects CUDA tensors of NL limbs");
      int8limb_decompose_perm(x.data_ptr<int64_t>(), out.data_ptr<int8_t>(),
                              (long)x.numel(), (int)NL, (long)x.size(1),
                              (long)Mhalf);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
  }, py::arg("x"), py::arg("out"), py::arg("NL"), py::arg("Mhalf"));
  m.def("matmul_s8limb_exact_bias_res_ts1", &matmul_s8limb_exact_bias_res_ts1,
        py::arg("A"), py::arg("B"), py::arg("cconst"), py::arg("C"),
        py::arg("bias"), py::arg("res"), py::arg("M"), py::arg("K"),
        py::arg("N"), py::arg("NL"), py::arg("LVLS"), py::arg("log2_div"),
        py::arg("Mhalf"), py::arg("seed"), py::arg("a_perm") = false,
        py::arg("device_seeds") = py::none(), py::arg("seed_offset") = 0);
  m.def("matmul_s8limb_exact_bias_res", &matmul_s8limb_exact_bias_res);
  m.def("matmul_s8limb_exact_scatter", &matmul_s8limb_exact_scatter,
        py::arg("A"), py::arg("B"), py::arg("cconst"), py::arg("C"),
        py::arg("bias"), py::arg("res"), py::arg("cmap"), py::arg("n_valid"),
        py::arg("M"), py::arg("K"), py::arg("N"), py::arg("ldc"),
        py::arg("NL"), py::arg("LVLS"), py::arg("log2_div"), py::arg("Mhalf"),
        py::arg("ts1_seed") = 0, py::arg("device_seeds") = py::none(),
        py::arg("seed_offset") = 0);
  m.def("decompose_limbs", &decompose_limbs);
}
