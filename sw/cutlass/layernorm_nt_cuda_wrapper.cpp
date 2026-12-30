#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <vector>
#include "aes_root.h"

void layernorm_nt_cuda_launch(const int64_t* x, const int64_t* gamma,
                              const int64_t* beta, const int64_t* w_tab,
                              int64_t* out,
                              long long P, long long H, long long eps_sum,
                              long long KC, long long K3, long long K2,
                              long long K1, long long K0, int log2S,
                              const unsigned long long* seeds,
                              const int64_t* device_seeds, long long seed_offset,
                              cudaStream_t stream);

torch::Tensor layernorm_nt_fused(torch::Tensor x, torch::Tensor gamma,
                                 torch::Tensor beta, torch::Tensor w_tab,
                                 int64_t eps_sum, int64_t KC, int64_t K3,
                                 int64_t K2, int64_t K1, int64_t K0, int64_t S,
                                 std::vector<int64_t> seeds,
                                 c10::optional<torch::Tensor> device_seeds
                                     = c10::nullopt,
                                 int64_t seed_offset = 0) {
    TORCH_CHECK(x.dtype() == torch::kInt64, "layernorm_nt_fused expects int64");
    TORCH_CHECK(x.is_cuda(), "layernorm_nt_fused expects a CUDA tensor");
    TORCH_CHECK(x.dim() == 2 && x.size(1) >= 1, "layernorm_nt_fused expects a 2D [2P, H] tensor");
    auto xc = x.contiguous();
    long long twoP = xc.size(0);
    TORCH_CHECK(twoP % 2 == 0, "dim0 must be even (stacked-party shares)");
    long long P = twoP / 2;
    long long H = xc.size(1);
    TORCH_CHECK(gamma.dtype() == torch::kInt64 && gamma.is_cuda()
                && gamma.numel() == H, "gamma must be a CUDA int64[H] tensor");
    TORCH_CHECK(beta.dtype() == torch::kInt64 && beta.is_cuda()
                && beta.numel() == H, "beta must be a CUDA int64[H] tensor");
    TORCH_CHECK(w_tab.dtype() == torch::kInt64 && w_tab.is_cuda()
                && w_tab.numel() == 64, "w_tab must be a CUDA int64[64] tensor");
    TORCH_CHECK(seeds.size() == 14, "layernorm_nt_fused expects 14 site seeds");
    TORCH_CHECK(S > 1 && (S & (S - 1)) == 0, "S must be a power of two > 1");
    int log2S = 0;
    while ((1LL << log2S) < S) ++log2S;
    auto gc = gamma.contiguous();
    auto bc = beta.contiguous();
    auto wtc = w_tab.contiguous();
    auto out = torch::empty_like(xc);
    unsigned long long hs[14];
    for (int k = 0; k < 14; ++k) hs[k] = (unsigned long long)seeds[k];
    const int64_t* seed_ptr = nullptr;
    if (device_seeds.has_value()) {
        const auto& sb = *device_seeds;
        TORCH_CHECK(sb.dtype() == torch::kInt64 && sb.is_cuda() && sb.is_contiguous(),
                    "device_seeds must be contiguous CUDA int64");
        TORCH_CHECK(sb.device() == xc.device() && seed_offset >= 0
                    && seed_offset + 14 <= sb.numel(),
                    "device_seeds does not contain the 14 requested seeds");
        seed_ptr = sb.data_ptr<int64_t>();
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    layernorm_nt_cuda_launch(xc.data_ptr<int64_t>(), gc.data_ptr<int64_t>(),
                             bc.data_ptr<int64_t>(), wtc.data_ptr<int64_t>(),
                             out.data_ptr<int64_t>(),
                             P, H, (long long)eps_sum, (long long)KC,
                             (long long)K3, (long long)K2, (long long)K1,
                             (long long)K0, log2S, hs,
                             seed_ptr,
                             seed_offset, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    MASKEDML_AES_ROOT_PYBIND(m);
    m.def("layernorm_nt_fused", &layernorm_nt_fused,
          "LayerNorm",
          py::arg("x"), py::arg("gamma"), py::arg("beta"), py::arg("w_tab"),
          py::arg("eps_sum"), py::arg("KC"), py::arg("K3"), py::arg("K2"),
          py::arg("K1"), py::arg("K0"), py::arg("S"), py::arg("seeds"),
          py::arg("device_seeds") = py::none(),
          py::arg("seed_offset") = 0);
}
