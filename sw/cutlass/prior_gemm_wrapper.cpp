#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>

#include "aes_root.h"

void prior_gemm_launch(
        int mode, bool yt,
        const int64_t* x, const int64_t* y, int64_t* z,
        long long h, long long G, long long M, long long K, long long N,
        long long sx0, long long sxg, long long sxm, long long sxk,
        long long sy0, long long syg, long long syk, long long syn,
        unsigned long long seed_r, unsigned long long seed_s, int yrep,
        int causal, const int64_t* starts, cudaStream_t stream);

torch::Tensor prior_gemm(
        torch::Tensor x, torch::Tensor y,
        int64_t mode, int64_t seed_r, int64_t seed_s,
        int64_t causal = 0,
        c10::optional<torch::Tensor> starts = c10::nullopt) {
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kInt64, "x must be CUDA int64");
    TORCH_CHECK(y.is_cuda() && y.dtype() == torch::kInt64, "y must be CUDA int64");
    TORCH_CHECK(mode == 0 || mode == 1, "mode must be 0 (Athanasiou) or 1 (Cassiers)");
    TORCH_CHECK(x.dim() == 4 && x.size(0) % 2 == 0, "x must be [2h, G, M, K]");
    TORCH_CHECK(y.dim() == 4 && y.size(0) == x.size(0) && y.size(2) == x.size(3),
                "y must be [2h, Gk, K, N]");
    TORCH_CHECK(y.size(1) > 0 && x.size(1) % y.size(1) == 0,
                "G must be a multiple of Gk");
    const long long h = x.size(0) / 2, G = x.size(1), M = x.size(2), K = x.size(3), N = y.size(3);
    TORCH_CHECK(M % 64 == 0 && N % 32 == 0 && K % 16 == 0,
                "prior_gemm requires M%64==0, N%32==0, K%16==0");
    TORCH_CHECK(causal == 0 || causal == 2 || causal == 3, "causal must be 0, 2, or 3");
    const int yrep = (int)(G / y.size(1));
    const int64_t* starts_ptr = nullptr;
    if (starts.has_value()) {
        const auto& st = *starts;
        TORCH_CHECK(st.is_cuda() && st.dtype() == torch::kInt64 && st.is_contiguous() && st.numel() >= h,
                    "starts must be contiguous CUDA int64 with >= h elements");
        starts_ptr = st.data_ptr<int64_t>();
    }
    const bool yt = (y.stride(2) == 1 && y.stride(3) != 1);
    auto z = torch::empty({2 * h * G, M, N}, x.options());
    prior_gemm_launch(
        (int)mode, yt,
        x.data_ptr<int64_t>(), y.data_ptr<int64_t>(), z.data_ptr<int64_t>(),
        h, G, M, K, N,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3),
        y.stride(0), y.stride(1), y.stride(2), y.stride(3),
        (unsigned long long)seed_r, (unsigned long long)seed_s, yrep,
        (int)causal, starts_ptr, at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return z;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    MASKEDML_AES_ROOT_PYBIND(m);
    m.attr("MODE_ATHANASIOU") = 0;
    m.attr("MODE_CASSIERS") = 1;
    m.def("prior_gemm", &prior_gemm,
          "Prior secret x secret tiled GEMM gadgets (Athanasiou et al., Cassiers et al. Alg. 1)",
          py::arg("x"), py::arg("y"), py::arg("mode"),
          py::arg("seed_r"), py::arg("seed_s"),
          py::arg("causal") = 0, py::arg("starts") = c10::nullopt);
}
