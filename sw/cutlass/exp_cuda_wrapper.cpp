#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include "aes_root.h"

void exp_cuda_launch(const int64_t* y, const int64_t* mask, int64_t* out,
                     long long N, long long F, int T, long long S,
                     unsigned long long seed,
                     const int64_t* device_seeds, long long seed_offset,
                     cudaStream_t stream);

torch::Tensor exp_fused(torch::Tensor y, torch::Tensor mask,
                        int64_t T, int64_t S, int64_t seed,
                        c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                        int64_t seed_offset = 0) {
    TORCH_CHECK(y.dtype() == torch::kInt64 && mask.dtype() == torch::kInt64,
                "exp_fused expects int64");
    TORCH_CHECK(y.is_cuda() && mask.is_cuda(), "exp_fused expects CUDA tensors");
    TORCH_CHECK(y.dim() == 2 && mask.dim() == 2, "exp_fused expects 2D tensors");
    TORCH_CHECK(y.sizes() == mask.sizes(), "exp_fused expects matching shapes");
    auto yc = y.contiguous();
    auto mc = mask.contiguous();
    long long twoN = yc.size(0);
    TORCH_CHECK(twoN % 2 == 0, "dim0 must be even (doubled batch)");
    long long N = twoN / 2;
    long long F = yc.size(1);
    auto out = torch::empty_like(yc);
    const int64_t* seed_ptr = nullptr;
    if (device_seeds.has_value()) {
        const auto& sb = *device_seeds;
        TORCH_CHECK(sb.dtype() == torch::kInt64 && sb.is_cuda() && sb.is_contiguous(),
                    "device_seeds must be contiguous CUDA int64");
        TORCH_CHECK(sb.device() == yc.device() && seed_offset >= 0
                    && seed_offset < sb.numel(), "device seed device/offset mismatch");
        seed_ptr = sb.data_ptr<int64_t>();
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    exp_cuda_launch(yc.data_ptr<int64_t>(), mc.data_ptr<int64_t>(),
                    out.data_ptr<int64_t>(), N, F, (int)T, (long long)S,
                    (unsigned long long)seed, seed_ptr, seed_offset,
                    stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    MASKEDML_AES_ROOT_PYBIND(m);
    m.def("exp_fused", &exp_fused, "exponential function",
          py::arg("y"), py::arg("mask"), py::arg("T"), py::arg("S"),
          py::arg("seed"), py::arg("device_seeds") = py::none(), py::arg("seed_offset") = 0);
}
