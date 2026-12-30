#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <vector>
#include "aes_root.h"

struct SiluPolyConsts {
    long long K0[10], K1[10];
    long long M0c, M1c, T1c, T2c;
};

void silu_poly_cuda_launch(const int64_t* x, const int64_t* up, int64_t* out,
                           long long total, long long S,
                           const SiluPolyConsts& C, unsigned long long seed,
                           const int64_t* device_seeds, long long seed_offset,
                           cudaStream_t stream);

torch::Tensor silu_poly_fused(torch::Tensor x, c10::optional<torch::Tensor> up,
                              int64_t S, int64_t nbits, int64_t cmpbits,
                              int64_t preshift, std::vector<int64_t> seeds,
                              bool tree, std::vector<int64_t> K0,
                              std::vector<int64_t> K1, int64_t M0, int64_t M1,
                              int64_t T1, int64_t T2,
                              c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                              int64_t seed_offset = 0) {
    TORCH_CHECK(x.dtype() == torch::kInt64, "silu_poly_fused expects int64");
    TORCH_CHECK(x.is_cuda(), "silu_poly_fused expects a CUDA tensor");
    TORCH_CHECK(x.dim() == 2, "silu_poly_fused expects a 2D [2N, F] tensor");
    TORCH_CHECK(nbits == 32 && cmpbits == 16 && preshift == 0 && tree && up.has_value() &&
                    S >= 2 && S <= (1LL << 29) && (S & (S - 1)) == 0,
                "silu_poly_fused expects a gate input up, 16-bit comparisons as a tree and a power-of-two scale");
    TORCH_CHECK(K0.size() == 10 && K1.size() == 10, "K0/K1 must hold the 10 coefficients of degree 9");
    auto xc = x.contiguous();
    long long twoN = xc.size(0);
    TORCH_CHECK(twoN % 2 == 0, "dim0 must be even (doubled batch)");
    long long N = twoN / 2;
    long long F = xc.size(1);

    TORCH_CHECK(seeds.size() == 16, "silu_poly_fused expects 16 sub-op seeds");

    SiluPolyConsts C;
    for (int i = 0; i < 10; ++i) {
        C.K0[i] = (long long)K0[i];
        C.K1[i] = (long long)K1[i];
    }
    C.M0c = (long long)M0; C.M1c = (long long)M1;
    C.T1c = (long long)T1; C.T2c = (long long)T2;

    torch::Tensor upc = up.value().contiguous();
    TORCH_CHECK(upc.dtype() == torch::kInt64 && upc.is_cuda(),
                "up must be a CUDA int64 tensor");
    TORCH_CHECK(upc.device() == xc.device(),
                "up must be on the same CUDA device as x");
    TORCH_CHECK(upc.sizes() == xc.sizes(), "up must match x shape");

    auto out = torch::empty_like(xc);
    const int64_t* seed_ptr = nullptr;
    const int64_t seed_count = 16;
    if (device_seeds.has_value()) {
        const auto& seed_buf = *device_seeds;
        TORCH_CHECK(seed_buf.dtype() == torch::kInt64 && seed_buf.is_cuda() &&
                    seed_buf.is_contiguous(),
                    "device_seeds must be a contiguous CUDA int64 tensor");
        TORCH_CHECK(seed_buf.device() == xc.device(),
                    "device_seeds must be on the same CUDA device as x");
        TORCH_CHECK(seed_offset >= 0 && seed_offset + seed_count <= seed_buf.numel(),
                    "device_seeds does not contain the requested SiLU seed block");
        seed_ptr = seed_buf.data_ptr<int64_t>();
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    silu_poly_cuda_launch(xc.data_ptr<int64_t>(), upc.data_ptr<int64_t>(),
                          out.data_ptr<int64_t>(), N * F, (long long)S, C,
                          (unsigned long long)seeds[0],
                          seed_ptr, (long long)seed_offset, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  MASKEDML_AES_ROOT_PYBIND(m);
    m.def("silu_poly_fused", &silu_poly_fused,
          "product of SiLU and a second input",
          py::arg("x"), py::arg("up"), py::arg("S"), py::arg("nbits"),
          py::arg("cmpbits"), py::arg("preshift"), py::arg("seeds"),
          py::arg("tree"), py::arg("K0"), py::arg("K1"), py::arg("M0"),
          py::arg("M1"), py::arg("T1"), py::arg("T2"),
          py::arg("device_seeds") = py::none(),
          py::arg("seed_offset") = 0);
}
