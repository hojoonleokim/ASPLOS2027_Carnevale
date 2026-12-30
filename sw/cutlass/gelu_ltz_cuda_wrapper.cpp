#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <vector>
#include "aes_root.h"

void gelu_ltz_cuda_launch(const int64_t* x, int64_t* out,
                          long long N, long long F, long long S,
                          long long c0, long long c1, long long c2,
                          long long c4, long long c6, long long cscale,
                          int preshift,
                          unsigned long long seed_cond2,
                          unsigned long long seed_cond1,
                          unsigned long long seed_gelu, const int64_t* device_seeds,
                          long long seed_offset,                           cudaStream_t stream);

torch::Tensor gelu_ltz_fused(torch::Tensor x, int64_t S,
                             int64_t c0, int64_t c1, int64_t c2,
                             int64_t c4, int64_t c6, int64_t cscale,
                             int64_t nbits, bool bitpack, int64_t preshift,
                             std::vector<int64_t> seeds, bool tree,
                             c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                             int64_t seed_offset = 0) {
    TORCH_CHECK(x.dtype() == torch::kInt64, "gelu_ltz_fused expects int64");
    TORCH_CHECK(x.is_cuda(), "gelu_ltz_fused expects a CUDA tensor");
    TORCH_CHECK(x.dim() == 2, "gelu_ltz_fused expects a 2D [2N, F] tensor");
    TORCH_CHECK(nbits == 32 && bitpack && tree && c6 != 0, "gelu_ltz_fused expects packed 32-bit comparisons as a tree and degree 6");
    TORCH_CHECK(preshift >= 0 && preshift < 64, "preshift must be in [0, 64)");
    TORCH_CHECK(seeds.size() == 3, "gelu_ltz_fused expects 3 sub-op seeds");
    TORCH_CHECK(S > 1 && S <= 65536 && (S & (S - 1)) == 0,
                "gelu_ltz_fused: S must be a power of two up to 2^16");
    auto xc = x.contiguous();
    long long twoN = xc.size(0);
    TORCH_CHECK(twoN % 2 == 0, "dim0 must be even (doubled batch)");
    long long N = twoN / 2;
    long long F = xc.size(1);
    auto out = torch::empty_like(xc);
    const int64_t* seed_ptr = nullptr;
    if (device_seeds.has_value()) {
        const auto& sb = *device_seeds;
        TORCH_CHECK(sb.dtype() == torch::kInt64 && sb.is_cuda() && sb.is_contiguous(),
                    "device_seeds must be contiguous CUDA int64");
        TORCH_CHECK(sb.device() == xc.device() && seed_offset >= 0
                    && seed_offset + 3 <= sb.numel(),
                    "device_seeds does not contain the 3 requested seeds");
        seed_ptr = sb.data_ptr<int64_t>();
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    gelu_ltz_cuda_launch(xc.data_ptr<int64_t>(), out.data_ptr<int64_t>(),
                         N, F, (long long)S, (long long)c0, (long long)c1,
                         (long long)c2, (long long)c4, (long long)c6,
                         (long long)cscale, (int)preshift,
                         (unsigned long long)seeds[0],
                         (unsigned long long)seeds[1],
                         (unsigned long long)seeds[2],
                         seed_ptr, seed_offset, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  MASKEDML_AES_ROOT_PYBIND(m);
    m.def("gelu_ltz_fused", &gelu_ltz_fused,
          "GELU",
          py::arg("x"), py::arg("S"), py::arg("c0"), py::arg("c1"),
          py::arg("c2"), py::arg("c4"), py::arg("c6"), py::arg("cscale"),
          py::arg("nbits"), py::arg("bitpack"), py::arg("preshift"),
          py::arg("seeds"), py::arg("tree") = true,
          py::arg("device_seeds") = py::none(), py::arg("seed_offset") = 0);
}
