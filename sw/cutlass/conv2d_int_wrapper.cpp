#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <ATen/ATen.h>
#include "conv2d_int.h"
#include "aes_root.h"

namespace maskedml {
bool conv2d_direct_pair_try(Conv2DParams const& p, const int64_t* I,
                            const int64_t* F, int64_t* O, int log2_div,
                            unsigned long long seed, const int64_t* seedp,
                            int seed_idx, cudaStream_t stream);
}

void conv2d64_pair(torch::Tensor &I, torch::Tensor &F, torch::Tensor &O, int N, int CI, int H, int W, int CO, int FH, int FW, int stride, int padding, int log2_div, int64_t seed,
                   c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                   int64_t seed_offset = 0)
{
    TORCH_CHECK(stride >= 1, "conv2d64: stride must be positive");
    struct Conv2DParams p = {
        .bin=0, .bout=0, .N=N, .H=H, .W=W, .CI=CI, .FH=FH, .FW=FW, .CO=CO,
        .zPadHLeft=padding, .zPadHRight=padding, .zPadWLeft=padding, .zPadWRight=padding,
        .strideH=stride, .strideW=stride};
    p.OH = ((p.H - p.FH + (p.zPadHLeft + p.zPadHRight)) / p.strideH) + 1;
    p.OW = ((p.W - p.FW + (p.zPadWLeft + p.zPadWRight)) / p.strideW) + 1;
    p.size_I = p.N * p.H * p.W * p.CI;
    p.size_F = p.CO * p.FH * p.FW * p.CI;
    p.size_O = p.N * p.OH * p.OW * p.CO;
    TORCH_CHECK(I.is_cuda() && F.is_cuda() && O.is_cuda() && I.nbytes() == 8 * p.size_I && F.nbytes() == 8 * p.size_F
                && O.nbytes() == 8 * p.size_O, "conv2d64 expects CUDA tensors of the given shape");
    const int64_t* seedp = nullptr;
    if (device_seeds.has_value()) {
        const auto& seeds = device_seeds.value();
        TORCH_CHECK(seeds.is_cuda() && seeds.dtype() == torch::kInt64
                    && seeds.is_contiguous() && seeds.dim() == 1,
                    "device_seeds must be a contiguous 1D int64 CUDA tensor");
        TORCH_CHECK(seeds.get_device() == I.get_device(),
                    "device_seeds must be on the same CUDA device as input");
        TORCH_CHECK(seed_offset >= 0 && seed_offset < seeds.numel(),
                    "seed_offset is outside device_seeds");
        seedp = seeds.data_ptr<int64_t>();
    }
    const bool done = maskedml::conv2d_direct_pair_try(
        p, I.data_ptr<int64_t>(), F.data_ptr<int64_t>(), O.data_ptr<int64_t>(),
        log2_div, (unsigned long long)seed, seedp, (int)seed_offset,
        at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    TORCH_CHECK(done, "conv2d64_pair does not support this shape");
}

int conv2d64(torch::Tensor &I, torch::Tensor &F, torch::Tensor &O,
             int N, int CI, int H, int W, int CO, int FH, int FW,
             int stride, int padding)
{
    TORCH_CHECK(stride >= 1, "conv2d64: stride must be positive");
    struct Conv2DParams p = {
        .bin=0, .bout=0, .N=N, .H=H, .W=W, .CI=CI, .FH=FH, .FW=FW, .CO=CO,
        .zPadHLeft=padding, .zPadHRight=padding, .zPadWLeft=padding, .zPadWRight=padding,
        .strideH=stride, .strideW=stride};
    p.OH = ((p.H - p.FH + (p.zPadHLeft + p.zPadHRight)) / p.strideH) + 1;
    p.OW = ((p.W - p.FW + (p.zPadWLeft + p.zPadWRight)) / p.strideW) + 1;
    p.size_I = p.N * p.H * p.W * p.CI;
    p.size_F = p.CO * p.FH * p.FW * p.CI;
    p.size_O = p.N * p.OH * p.OW * p.CO;
    TORCH_CHECK(I.is_cuda() && F.is_cuda() && O.is_cuda() && I.nbytes() == 8 * p.size_I && F.nbytes() == 8 * p.size_F
                && O.nbytes() == 8 * p.size_O, "conv2d64 expects CUDA tensors of the given shape");
    cutlass_conv2d64(p, I.data_ptr<int64_t>(), F.data_ptr<int64_t>(), O.data_ptr<int64_t>());
    return 0;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  MASKEDML_AES_ROOT_PYBIND(m);
  m.def("conv2d64", &conv2d64,
        py::arg("I"), py::arg("F"), py::arg("O"), py::arg("N"), py::arg("CI"),
        py::arg("H"), py::arg("W"), py::arg("CO"), py::arg("FH"), py::arg("FW"),
        py::arg("stride"), py::arg("padding"));
  m.def("conv2d64_pair", &conv2d64_pair,
        py::arg("I"), py::arg("F"), py::arg("O"), py::arg("N"),
        py::arg("CI"), py::arg("H"), py::arg("W"), py::arg("CO"),
        py::arg("FH"), py::arg("FW"), py::arg("stride"), py::arg("padding"),
        py::arg("log2_div"), py::arg("seed"),
        py::arg("device_seeds") = c10::nullopt, py::arg("seed_offset") = 0);
}
