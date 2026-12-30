#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <vector>
#include "aes_root.h"

void invsqrt_chain_cuda_launch(const int64_t* x, unsigned long long pre, int64_t* out,
                               const int64_t* w_tab,
                               long long N, long long F,
                               long long eps_sum,
                               long long KC, long long K3, long long K2,
                               long long K1, long long K0,
                               int log2S,
                               const unsigned long long* seeds,
                               const int64_t* device_seeds, long long seed_offset,
                               cudaStream_t stream);

torch::Tensor invsqrt_chain_fused(torch::Tensor x, torch::Tensor w_tab,
                                  int64_t eps_sum, int64_t KC, int64_t K3,
                                  int64_t K2, int64_t K1, int64_t K0,
                                  int64_t S,
                                  std::vector<int64_t> seeds,
                                  c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                                  int64_t seed_offset = 0,
                                  int64_t pre_scale = 1) {
    TORCH_CHECK(x.dtype() == torch::kInt64, "invsqrt_chain_fused expects int64");
    TORCH_CHECK(x.is_cuda(), "invsqrt_chain_fused expects a CUDA tensor");
    TORCH_CHECK(x.dim() == 2, "invsqrt_chain_fused expects a 2D [2M, R] tensor");
    TORCH_CHECK(w_tab.dtype() == torch::kInt64 && w_tab.is_cuda()
                && w_tab.numel() == 64, "w_tab must be a CUDA int64[64] tensor");
    TORCH_CHECK(seeds.size() == 12, "invsqrt_chain_fused expects 12 stage seeds");
    TORCH_CHECK(S > 1 && (S & (S - 1)) == 0, "S must be a power of two > 1");
    auto xc = x.contiguous();
    long long twoM = xc.size(0);
    TORCH_CHECK(twoM % 2 == 0, "dim0 must be even (stacked-party shares)");
    long long N = twoM / 2;
    long long F = xc.size(1);
    int log2S = 0;
    while ((1LL << log2S) < S) ++log2S;
    auto wc = w_tab.contiguous();
    auto out = torch::empty_like(xc);
    unsigned long long hs[12];
    for (int k = 0; k < 12; ++k) hs[k] = (unsigned long long)seeds[k];
    const int64_t* seed_ptr = nullptr;
    if (device_seeds.has_value()) {
        const auto& sb = *device_seeds;
        TORCH_CHECK(sb.dtype() == torch::kInt64 && sb.is_cuda() && sb.is_contiguous(),
                    "device_seeds must be contiguous CUDA int64");
        TORCH_CHECK(sb.device() == xc.device() && seed_offset >= 0
                    && seed_offset + 12 <= sb.numel(),
                    "device_seeds does not contain the 12 requested seeds");
        seed_ptr = sb.data_ptr<int64_t>();
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    invsqrt_chain_cuda_launch(xc.data_ptr<int64_t>(), (unsigned long long)pre_scale,
                              out.data_ptr<int64_t>(),
                              wc.data_ptr<int64_t>(), N, F,
                              (long long)eps_sum, (long long)KC, (long long)K3,
                              (long long)K2, (long long)K1, (long long)K0,
                              log2S, hs,
                              seed_ptr, seed_offset, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    MASKEDML_AES_ROOT_PYBIND(m);
    m.def("invsqrt_chain_fused", &invsqrt_chain_fused,
          "inverse square root",
          py::arg("x"), py::arg("w_tab"), py::arg("eps_sum"), py::arg("KC"),
          py::arg("K3"), py::arg("K2"), py::arg("K1"), py::arg("K0"),
          py::arg("S"), py::arg("seeds"), py::arg("device_seeds") = py::none(),
          py::arg("seed_offset") = 0, py::arg("pre_scale") = 1);
}
