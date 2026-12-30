#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include "aes_root.h"

void ltz_cuda_launch(const int64_t* x, int64_t* out,
                     long long N, long long F, int nbits, bool packed,
                     unsigned long long seed,
                     const int64_t* device_seeds, long long seed_offset,
                     cudaStream_t stream);

torch::Tensor ltz_fused(torch::Tensor x, int64_t nbits, int64_t seed, bool bitpack,
                        bool tree,
                        c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                        int64_t seed_offset = 0) {
    TORCH_CHECK(x.dtype() == torch::kInt64, "ltz_fused expects int64");
    TORCH_CHECK(x.is_cuda(), "ltz_fused expects a CUDA tensor");
    TORCH_CHECK(x.dim() == 2, "ltz_fused expects a 2D [2N, F] tensor");
    TORCH_CHECK((nbits == 32 || nbits == 64) && tree, "ltz_fused expects 32 or 64 bits and the tree comparison");
    auto xc = x.contiguous();
    long long twoN = xc.size(0);
    TORCH_CHECK(twoN % 2 == 0, "dim0 must be even (doubled batch)");
    long long N = twoN / 2;
    long long F = xc.size(1);
    auto out = torch::empty_like(xc);
    const int64_t* seed_ptr = nullptr;
    if (device_seeds.has_value()) {
        const auto& seeds = *device_seeds;
        TORCH_CHECK(seeds.dtype() == torch::kInt64 && seeds.is_cuda() &&
                    seeds.is_contiguous(),
                    "device_seeds must be a contiguous CUDA int64 tensor");
        TORCH_CHECK(seeds.device() == xc.device(),
                    "device_seeds must be on the same CUDA device as x");
        TORCH_CHECK(seed_offset >= 0 && seed_offset < seeds.numel(),
                    "device seed offset is out of range");
        seed_ptr = seeds.data_ptr<int64_t>();
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    ltz_cuda_launch(xc.data_ptr<int64_t>(), out.data_ptr<int64_t>(),
                    N, F, (int)nbits, bitpack && nbits < 64, (unsigned long long)seed,
                    seed_ptr, (long long)seed_offset, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    MASKEDML_AES_ROOT_PYBIND(m);
    m.def("ltz_fused", &ltz_fused, "comparison with zero",
          py::arg("x"), py::arg("nbits"), py::arg("seed"), py::arg("bitpack"),
          py::arg("tree") = true,
          py::arg("device_seeds") = py::none(), py::arg("seed_offset") = 0);
}
