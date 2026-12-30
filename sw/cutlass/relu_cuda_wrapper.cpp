#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <optional>
#include "aes_root.h"

void relu_ts_cuda_launch_packed_cl(const int64_t* x, const int64_t* rs, int64_t* out,
                                    long long N, long long F, long long C,
                                    int preshift,
                                    unsigned long long seed,
                                    int gap_k, unsigned long long gap_seed,
                                    const int64_t* gap_bias,
                                    const int64_t* device_seeds, long long seed_offset,
                                    cudaStream_t stream);

torch::Tensor relu_ts_fused_cl(torch::Tensor x, int64_t C, int64_t nbits, int64_t seed,
                                std::optional<torch::Tensor> res, int64_t preshift,
                                int64_t gap_k, int64_t gap_seed,
                                torch::Tensor gap_bias,
                                bool tree = true,
                                c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                                int64_t seed_offset = 0) {
    TORCH_CHECK(x.dtype() == torch::kInt64, "relu_ts_fused_cl expects int64");
    TORCH_CHECK(x.is_cuda(), "relu_ts_fused_cl expects a CUDA tensor");
    TORCH_CHECK(x.dim() == 2, "relu_ts_fused_cl expects a 2D [2N, F] tensor");
    TORCH_CHECK(x.is_contiguous(), "relu_ts_fused_cl expects a contiguous (zero-copy CL view) tensor");
    TORCH_CHECK(nbits == 32 && tree, "relu_ts_fused_cl expects 32-bit comparisons as a tree");
    TORCH_CHECK(preshift >= 0 && preshift < 64, "preshift must be in [0, 64)");
    TORCH_CHECK(gap_k > 0 && gap_k <= 29, "gap_k must be in [1, 29]");
    long long twoN = x.size(0);
    TORCH_CHECK(twoN % 2 == 0, "dim0 must be even (doubled batch)");
    long long N = twoN / 2;
    long long F = x.size(1);
    TORCH_CHECK(C > 0 && F % C == 0, "dim1 must be divisible by C");
    TORCH_CHECK(gap_bias.dtype() == torch::kInt64 && gap_bias.is_cuda()
                && gap_bias.is_contiguous() && gap_bias.numel() == C,
                "gap_bias must be a contiguous int64 CUDA tensor of numel C");
    const int64_t* rs = nullptr;
    if (res.has_value()) {
        TORCH_CHECK(res->dtype() == torch::kInt64, "relu_ts_fused_cl res expects int64");
        TORCH_CHECK(res->is_cuda(), "relu_ts_fused_cl res expects a CUDA tensor");
        TORCH_CHECK(res->sizes() == x.sizes(), "relu_ts_fused_cl res must match x's shape");
        TORCH_CHECK(res->is_contiguous(), "relu_ts_fused_cl res must be contiguous (same CL order as x)");
        rs = res->data_ptr<int64_t>();
    }
    auto out = torch::empty_like(x);
    auto stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK((F / C) % 2 == 0, "two packed lanes need an even number of pixels");
    const int64_t* seed_ptr = nullptr;
    if (device_seeds.has_value()) {
        const auto& sb = *device_seeds;
        TORCH_CHECK(sb.dtype() == torch::kInt64 && sb.is_cuda() && sb.is_contiguous(),
                    "device_seeds must be a contiguous CUDA int64 tensor");
        TORCH_CHECK(sb.device() == x.device(),
                    "device_seeds must be on the same CUDA device as x");
        TORCH_CHECK(seed_offset >= 0 && seed_offset + 2 <= sb.numel(),
                    "device_seeds does not contain the 2 requested seeds");
        seed_ptr = sb.data_ptr<int64_t>();
    }
    relu_ts_cuda_launch_packed_cl(x.data_ptr<int64_t>(), rs, out.data_ptr<int64_t>(),
                                   N, F, C, (int)preshift,
                                   (unsigned long long)seed, (int)gap_k, (unsigned long long)gap_seed,
                                   gap_bias.data_ptr<int64_t>(), seed_ptr, (long long)seed_offset,
                                   stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    MASKEDML_AES_ROOT_PYBIND(m);
    m.def("relu_ts_fused_cl", &relu_ts_fused_cl,
          "truncation and ReLU",
          py::arg("x"), py::arg("C"), py::arg("nbits"), py::arg("seed"),
          py::arg("res") = py::none(), py::arg("preshift") = 0,
          py::arg("gap_k") = 16, py::arg("gap_seed") = 0,
          py::arg("gap_bias") = torch::Tensor(),
          py::arg("tree") = true, py::arg("device_seeds") = py::none(),
          py::arg("seed_offset") = 0);
}
