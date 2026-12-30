#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include "aes_root.h"

void pini_mul_cuda_launch(const int64_t* x, const int64_t* y, const int64_t* xs,
                            int64_t* out, long long N, long long F,
                            unsigned long long seed, long long log2_div,
                            long long y_coldiv, long long xs_coldiv,
                            const int64_t* device_seeds, long long seed_offset,
                            cudaStream_t stream);

torch::Tensor pini_mul_fused(torch::Tensor x, torch::Tensor y, int64_t seed,
                               int64_t trunc_scale, int64_t y_coldiv,
                               std::optional<torch::Tensor> xs = std::nullopt,
                               int64_t xs_coldiv = 1,
                               c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                               int64_t seed_offset = 0) {
    TORCH_CHECK(x.dtype() == torch::kInt64 && y.dtype() == torch::kInt64,
                "pini_mul_fused expects int64");
    TORCH_CHECK(x.is_cuda() && y.is_cuda(), "pini_mul_fused expects CUDA tensors");
    TORCH_CHECK(x.dim() == 2 && y.dim() == 2, "pini_mul_fused expects 2D tensors");
    TORCH_CHECK(trunc_scale >= 1 && trunc_scale <= (1LL << 29) && (trunc_scale & (trunc_scale - 1)) == 0,
                "pini_mul_fused expects a power-of-two trunc_scale up to 2^29");
    TORCH_CHECK(y_coldiv >= 1, "y_coldiv must be >= 1");
    long long log2_div = 0;
    while ((1LL << log2_div) < trunc_scale) log2_div++;
    auto xc = x.contiguous();
    auto yc = y.contiguous();
    long long twoN = xc.size(0);
    TORCH_CHECK(twoN % 2 == 0, "dim0 must be even (doubled batch)");
    long long N = twoN / 2;
    long long F = xc.size(1);
    TORCH_CHECK(F % y_coldiv == 0, "F must be divisible by y_coldiv");
    TORCH_CHECK(yc.size(0) == twoN && yc.size(1) == F / y_coldiv,
                "pini_mul_fused expects y of shape [2N, F/y_coldiv]");
    torch::Tensor xsc;
    const int64_t* xs_p = nullptr;
    if (xs.has_value()) {
        TORCH_CHECK(xs->dtype() == torch::kInt64 && xs->is_cuda() && xs->dim() == 2,
                    "pini_mul_fused xs expects a 2D int64 CUDA tensor");
        TORCH_CHECK(xs_coldiv >= 1 && F % xs_coldiv == 0, "F must be divisible by xs_coldiv");
        xsc = xs->contiguous();
        TORCH_CHECK(xsc.size(0) == twoN && xsc.size(1) == F / xs_coldiv,
                    "pini_mul_fused expects xs of shape [2N, F/xs_coldiv]");
        xs_p = xsc.data_ptr<int64_t>();
    }
    auto out = torch::empty_like(xc);
    const int64_t* seed_ptr = nullptr;
    if (device_seeds.has_value()) {
        const auto& seeds = *device_seeds;
        TORCH_CHECK(seeds.dtype() == torch::kInt64 && seeds.is_cuda() &&
                    seeds.is_contiguous(),
                    "device_seeds must be a contiguous CUDA int64 tensor");
        TORCH_CHECK(seeds.device() == xc.device() && yc.device() == xc.device(),
                    "device_seeds and operands must share a CUDA device");
        TORCH_CHECK(seed_offset >= 0 && seed_offset < seeds.numel(),
                    "device seed offset is out of range");
        seed_ptr = seeds.data_ptr<int64_t>();
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    pini_mul_cuda_launch(xc.data_ptr<int64_t>(), yc.data_ptr<int64_t>(), xs_p,
                           out.data_ptr<int64_t>(), N, F,
                           (unsigned long long)seed, log2_div, y_coldiv, xs_coldiv,
                           seed_ptr,
                           (long long)seed_offset, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    MASKEDML_AES_ROOT_PYBIND(m);
    m.def("pini_mul_fused", &pini_mul_fused, "elementwise product",
          py::arg("x"), py::arg("y"), py::arg("seed"), py::arg("trunc_scale") = 1,
          py::arg("y_coldiv") = 1, py::arg("xs") = py::none(),
          py::arg("xs_coldiv") = 1, py::arg("device_seeds") = py::none(),
          py::arg("seed_offset") = 0);
}
