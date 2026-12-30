#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include "aes_keysched.h"
#include "aes_root.h"

void aes_fill_launch(int64_t* out, long long n, unsigned long long nonce,
                     int bits, const int64_t* seedp, long long seed_idx,
                     cudaStream_t stream);

// Fill out with random words of the given number of bits
static void fill(torch::Tensor out, int64_t nonce, int64_t bits,
                 c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                 int64_t seed_offset = 0) {
    TORCH_CHECK(out.dtype() == torch::kInt64 && out.is_cuda() && out.is_contiguous(),
                "aes fill expects a contiguous CUDA int64 tensor");
    TORCH_CHECK(bits >= 1 && bits <= 64, "bits must be in [1, 64]");
    const int64_t* seedp = nullptr;
    if (device_seeds.has_value() && device_seeds->defined()) {
        TORCH_CHECK(device_seeds->device() == out.device() && seed_offset >= 0 && seed_offset < device_seeds->numel(),
                    "device_seeds must contain the seed, on the device of out");
        seedp = device_seeds->data_ptr<int64_t>();
    }
    aes_fill_launch(out.data_ptr<int64_t>(), out.numel(),
                    (unsigned long long)nonce, (int)bits, seedp,
                    (long long)seed_offset,
                    at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    MASKEDML_AES_ROOT_PYBIND(m);
    m.def("fill", &fill, "random words",
          py::arg("out"), py::arg("nonce"), py::arg("bits") = 64,
          py::arg("device_seeds") = c10::nullopt, py::arg("seed_offset") = 0);
}
