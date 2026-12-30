#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>

#include "aes_root.h"

void launch_goubin_trunc(const int64_t*, int64_t*, long long, int, unsigned long long, cudaStream_t);
void launch_coron_trunc(const int64_t*, int64_t*, long long, int, unsigned long long, cudaStream_t);
void launch_athanasiou_trunc(const int64_t*, int64_t*, long long, int, unsigned long long, cudaStream_t);

namespace {
template <void (*LAUNCH)(const int64_t*, int64_t*, long long, int, unsigned long long, cudaStream_t)>
torch::Tensor run_trunc(torch::Tensor x, int64_t k, int64_t mode, int64_t seed) {
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kInt64 && x.is_contiguous() && x.size(0) % 2 == 0,
                "expects a contiguous CUDA int64 share stack");
    TORCH_CHECK(k >= 1 && k <= 62 && (mode == 0 || mode == 2), "expects 1 <= k <= 62 and mode in {0, 2}");
    auto out = torch::empty_like(x);
    LAUNCH(x.data_ptr<int64_t>(), out.data_ptr<int64_t>(), x.numel() / 2, (int)k,
           (unsigned long long)seed, at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    MASKEDML_AES_ROOT_PYBIND(m);
    m.def("goubin_trunc", &run_trunc<launch_goubin_trunc>, "Brosch et al. + Goubin truncation",
          py::arg("x"), py::arg("k"), py::arg("mode"), py::arg("seed"));
    m.def("coron_trunc", &run_trunc<launch_coron_trunc>, "Brosch et al. + Coron et al. truncation",
          py::arg("x"), py::arg("k"), py::arg("mode"), py::arg("seed"));
    m.def("athanasiou_trunc", &run_trunc<launch_athanasiou_trunc>, "Athanasiou et al. Alg. 3 truncation",
          py::arg("x"), py::arg("k"), py::arg("mode"), py::arg("seed"));
}
