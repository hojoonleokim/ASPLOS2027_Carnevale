#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include "aes_root.h"

int bmm_direct_hpc_launch(const int64_t* x, const int64_t* y, int64_t* z,
                          long long h, long long G, long long M, long long K,
                          long long N,
                          long long sx0, long long sxg, long long sxm,
                          long long sxk,
                          long long sy0, long long syg, long long syk,
                          long long syn,
                          unsigned long long seed_r,
                          unsigned long long seed_s, long long yrep,
                          const int64_t* device_seeds, long long seed_offset,
                          int ts_k, int ts_k2, long long cmul,
                          unsigned long long seed_t, unsigned long long seed_t2,
                          cudaStream_t stream);

static void check_i64_cuda(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.dtype() == torch::kInt64, name, " expects int64");
    TORCH_CHECK(t.is_cuda(), name, " expects a CUDA tensor");
}

static const int64_t* device_seed_ptr(
        const c10::optional<torch::Tensor>& device_seeds,
        const torch::Tensor& ref, int64_t seed_offset, int64_t count) {
    if (!device_seeds.has_value()) return nullptr;
    const auto& seeds = *device_seeds;
    TORCH_CHECK(seeds.dtype() == torch::kInt64 && seeds.is_cuda() &&
                seeds.is_contiguous(),
                "device_seeds must be a contiguous CUDA int64 tensor");
    TORCH_CHECK(seeds.device() == ref.device(),
                "device_seeds must be on the same CUDA device as the operands");
    TORCH_CHECK(seed_offset >= 0 && seed_offset + count <= seeds.numel(),
                "device_seeds does not contain the requested seed range");
    return seeds.data_ptr<int64_t>();
}

static int64_t gqa_rep(const torch::Tensor& x, const torch::Tensor& y,
                       const char* who) {
    TORCH_CHECK(y.dim() == 4 && y.size(0) == x.size(0) && y.size(2) == x.size(3),
                who, " expects y [2h, Gy, K, N]");
    TORCH_CHECK(y.size(1) > 0 && x.size(1) % y.size(1) == 0, who,
                ": q-heads must be a multiple of kv-heads");
    return x.size(1) / y.size(1);
}

std::tuple<torch::Tensor, int64_t> bmm_direct_hpc(
        torch::Tensor x, torch::Tensor y, int64_t seed_r, int64_t seed_s,
        c10::optional<torch::Tensor> device_seeds = c10::nullopt,
        int64_t seed_offset = 0, int64_t ts_k = 0, int64_t ts_k2 = 0,
        int64_t cmul = 0, int64_t seed_t = 0, int64_t seed_t2 = 0) {
    check_i64_cuda(x, "bmm_direct_hpc");
    check_i64_cuda(y, "bmm_direct_hpc");
    TORCH_CHECK(x.dim() == 4 && x.size(0) % 2 == 0, "bmm_direct_hpc expects x [2h, G, M, K]");
    TORCH_CHECK(ts_k >= 0 && ts_k <= 29 && ts_k2 >= 0 && ts_k2 <= 29, "bmm_direct_hpc ts_k out of range");
    const int64_t rep = gqa_rep(x, y, "bmm_direct_hpc");
    long long h = x.size(0) / 2, G = x.size(1), M = x.size(2), K = x.size(3), N = y.size(3);
    auto z = torch::empty({2 * h * G, M, N}, x.options());
    const int64_t nseeds = 2 + (ts_k ? 1 : 0) + (ts_k2 ? 1 : 0);
    const int64_t* seed_ptr = device_seed_ptr(device_seeds, x, seed_offset, nseeds);
    if (device_seeds.has_value())
        TORCH_CHECK(device_seeds->device() == y.device(),
                    "device_seeds and both operands must share a CUDA device");
    auto stream = at::cuda::getCurrentCUDAStream();
    int code = bmm_direct_hpc_launch(x.data_ptr<int64_t>(), y.data_ptr<int64_t>(),
                                     z.data_ptr<int64_t>(), h, G, M, K, N,
                                     x.stride(0), x.stride(1), x.stride(2), x.stride(3),
                                     y.stride(0), y.stride(1), y.stride(2), y.stride(3),
                                     (unsigned long long)seed_r,
                                     (unsigned long long)seed_s, rep, seed_ptr,
                                     (long long)seed_offset, (int)ts_k, (int)ts_k2,
                                     (long long)cmul, (unsigned long long)seed_t,
                                     (unsigned long long)seed_t2, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    TORCH_CHECK(code != 0, "bmm_direct_hpc: unsupported shape");
    return std::make_tuple(z, (int64_t)(code == 2));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  MASKEDML_AES_ROOT_PYBIND(m);
    m.def("bmm_direct_hpc", &bmm_direct_hpc,
          "product of two masked matrices; also returns 1 if the truncation is done",
          py::arg("x"), py::arg("y"), py::arg("seed_r"), py::arg("seed_s"),
          py::arg("device_seeds") = py::none(), py::arg("seed_offset") = 0,
          py::arg("ts_k") = 0, py::arg("ts_k2") = 0, py::arg("cmul") = 0,
          py::arg("seed_t") = 0, py::arg("seed_t2") = 0);
}
