#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <vector>
#include "aes_root.h"

void exp_chain_cuda_launch(const int64_t* x, int64_t* out,
                           long long N, long long F, int T, long long S,
                           long long prediv, const unsigned long long* seeds,
                           const int64_t* sd, long long sbase,                            cudaStream_t stream);

void log_chain_cuda_launch(const int64_t* x, int64_t* out,
                           long long N, long long F, int T, int order, int expT,
                           long long S, long long prediv,
                           const long long* coeffs,
                           const unsigned long long* seeds, int n_seeds,
                           const int64_t* sd, long long sbase,                            cudaStream_t stream);

static const int64_t* chain_seed_ptr(const c10::optional<torch::Tensor>& sd,
                                     int64_t base, size_t n) {
    if (!sd.has_value()) return nullptr;
    TORCH_CHECK(sd->dtype() == torch::kInt64 && sd->is_cuda() && sd->is_contiguous(),
                "device_seeds must be a contiguous CUDA int64 tensor");
    TORCH_CHECK(base >= 0 && base + (int64_t)n <= sd->numel(),
                "device seed block is outside device_seeds");
    return sd->data_ptr<int64_t>();
}

torch::Tensor exp_chain_fused(torch::Tensor x, int64_t T, int64_t S,
                              std::vector<int64_t> seeds,
                              c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                              int64_t seed_offset = 0) {
    TORCH_CHECK(x.dtype() == torch::kInt64, "exp_chain_fused expects int64");
    TORCH_CHECK(x.is_cuda(), "exp_chain_fused expects a CUDA tensor");
    TORCH_CHECK(x.dim() == 2, "exp_chain_fused expects a 2D [2N, F] tensor");
    TORCH_CHECK((int64_t)seeds.size() == T, "exp_chain_fused expects T sub-op seeds");
    TORCH_CHECK(T >= 1 && T <= 29, "exp_chain_fused: T out of range");
    TORCH_CHECK(S > 1 && S <= (1LL << 29) && (S & (S - 1)) == 0, "exp_chain_fused: S must be a power of two up to 2^29");
    auto xc = x.contiguous();
    long long twoN = xc.size(0);
    TORCH_CHECK(twoN % 2 == 0, "dim0 must be even (doubled batch)");
    long long N = twoN / 2;
    long long F = xc.size(1);
    auto out = torch::empty_like(xc);
    auto stream = at::cuda::getCurrentCUDAStream();
    exp_chain_cuda_launch(xc.data_ptr<int64_t>(), out.data_ptr<int64_t>(),
                          N, F, (int)T, (long long)S, (long long)1 << T,
                          reinterpret_cast<const unsigned long long*>(seeds.data()),
                          chain_seed_ptr(device_seeds, seed_offset, seeds.size()),
                          (long long)seed_offset, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor log_chain_fused(torch::Tensor x, int64_t T, int64_t order,
                              int64_t expT, int64_t S,
                              std::vector<int64_t> seeds,
                              std::vector<int64_t> coeffs,
                              c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                              int64_t seed_offset = 0) {
    TORCH_CHECK(x.dtype() == torch::kInt64, "log_chain_fused expects int64");
    TORCH_CHECK(x.is_cuda(), "log_chain_fused expects a CUDA tensor");
    TORCH_CHECK(x.dim() == 2, "log_chain_fused expects a 2D [2N, F] tensor");
    int64_t n_seeds = expT + T * (expT + order);
    TORCH_CHECK((int64_t)seeds.size() == n_seeds, "log_chain_fused: bad seed count");
    TORCH_CHECK(n_seeds <= 48, "log_chain_fused: seed pack overflow");
    TORCH_CHECK((int64_t)coeffs.size() == order - 1, "log_chain_fused: bad coeff count");
    TORCH_CHECK(order >= 2 && order <= 9, "log_chain_fused: order out of range");
    TORCH_CHECK(S > 1 && S <= (1LL << 29) && (S & (S - 1)) == 0, "log_chain_fused: S must be a power of two up to 2^29");
    TORCH_CHECK(expT >= 1 && expT <= 29, "log_chain_fused: expT out of range");
    auto xc = x.contiguous();
    long long twoN = xc.size(0);
    TORCH_CHECK(twoN % 2 == 0, "dim0 must be even (doubled batch)");
    long long N = twoN / 2;
    long long F = xc.size(1);
    auto out = torch::empty_like(xc);
    auto stream = at::cuda::getCurrentCUDAStream();
    log_chain_cuda_launch(xc.data_ptr<int64_t>(), out.data_ptr<int64_t>(),
                          N, F, (int)T, (int)order, (int)expT,
                          (long long)S, (long long)1 << expT,
                          reinterpret_cast<const long long*>(coeffs.data()),
                          reinterpret_cast<const unsigned long long*>(seeds.data()),
                          (int)n_seeds,
                          chain_seed_ptr(device_seeds, seed_offset, seeds.size()),
                          (long long)seed_offset, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    MASKEDML_AES_ROOT_PYBIND(m);
    m.def("exp_chain_fused", &exp_chain_fused,
          "exponential function",
          py::arg("x"), py::arg("T"), py::arg("S"), py::arg("seeds"),
          py::arg("device_seeds") = py::none(), py::arg("seed_offset") = 0);
    m.def("log_chain_fused", &log_chain_fused,
          "logarithm",
          py::arg("x"), py::arg("T"), py::arg("order"), py::arg("expT"), py::arg("S"),
          py::arg("seeds"), py::arg("coeffs"),
          py::arg("device_seeds") = py::none(), py::arg("seed_offset") = 0);
}
