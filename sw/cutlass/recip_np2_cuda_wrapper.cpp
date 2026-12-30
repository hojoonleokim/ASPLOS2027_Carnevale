#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <vector>
#include "aes_root.h"

void recip_np2_cuda_launch(const int64_t* x, int64_t* out,
                           long long N, long long F,
                           long long KC, long long K3, long long K2,
                           long long K1, long long K0,
                           int log2S, int newton, long long rnd,
                           const unsigned long long* seeds,
                           const int64_t* device_seeds, long long seed_offset,
                           cudaStream_t stream);

torch::Tensor recip_np2_fused(torch::Tensor x, int64_t KC, int64_t K3,
                              int64_t K2, int64_t K1, int64_t K0,
                              int64_t S,
                              std::vector<int64_t> seeds,
                              bool newton = true, int64_t rnd = 32768,
                              c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                              int64_t seed_offset = 0) {
    TORCH_CHECK(x.dtype() == torch::kInt64, "recip_np2_fused expects int64");
    TORCH_CHECK(x.is_cuda(), "recip_np2_fused expects a CUDA tensor");
    TORCH_CHECK(x.dim() == 2, "recip_np2_fused expects a 2D [2M, R] tensor");
    TORCH_CHECK(seeds.size() == 14, "recip_np2_fused expects 14 stage seeds");
    TORCH_CHECK(S > 1 && (S & (S - 1)) == 0, "S must be a power of two > 1");
    TORCH_CHECK(rnd >= 0 && rnd < S,
                "rnd must lie in [0, S) -- rnd >= S would lift the benign "
                "wr = 0 rows off y in {0, 1}");
    auto xc = x.contiguous();
    long long twoM = xc.size(0);
    TORCH_CHECK(twoM % 2 == 0, "dim0 must be even (stacked-party shares)");
    long long N = twoM / 2;
    long long F = xc.size(1);
    int log2S = 0;
    while ((1LL << log2S) < S) ++log2S;
    auto out = torch::empty_like(xc);
    unsigned long long hs[14];
    for (int k = 0; k < 14; ++k) hs[k] = (unsigned long long)seeds[k];
    const int64_t* seed_ptr = nullptr;
    if (device_seeds.has_value()) {
        const auto& seed_buf = *device_seeds;
        TORCH_CHECK(seed_buf.dtype() == torch::kInt64 && seed_buf.is_cuda() &&
                    seed_buf.is_contiguous(),
                    "device_seeds must be a contiguous CUDA int64 tensor");
        TORCH_CHECK(seed_buf.device() == xc.device(),
                    "device_seeds must be on the same CUDA device as x");
        TORCH_CHECK(seed_offset >= 0 && seed_offset + 14 <= seed_buf.numel(),
                    "device_seeds does not contain the 14 requested seeds");
        seed_ptr = seed_buf.data_ptr<int64_t>();
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    recip_np2_cuda_launch(xc.data_ptr<int64_t>(), out.data_ptr<int64_t>(),
                          N, F, (long long)KC, (long long)K3, (long long)K2,
                          (long long)K1, (long long)K0,
                          log2S, newton ? 1 : 0,
                          (long long)rnd, hs, seed_ptr,
                          (long long)seed_offset, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    MASKEDML_AES_ROOT_PYBIND(m);
    m.def("recip_np2_fused", &recip_np2_fused,
          "reciprocal",
          py::arg("x"), py::arg("KC"), py::arg("K3"), py::arg("K2"),
          py::arg("K1"), py::arg("K0"), py::arg("S"), py::arg("seeds"),
          py::arg("newton") = true, py::arg("rnd") = 32768,
          py::arg("device_seeds") = py::none(), py::arg("seed_offset") = 0);
}
