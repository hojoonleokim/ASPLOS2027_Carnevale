#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include "aes_root.h"

void ts_apply_launch(const int64_t* x, int64_t* out, long long half,
                     int k, int mode, unsigned long long seed,
                     const int64_t* device_seeds, long long seed_offset,
                     cudaStream_t stream);
void ts_apply_ep_launch(const int64_t* x, int64_t* out, long long half,
                        int k, int mode, unsigned long long seed,
                        const int64_t* bias, const int64_t* res,
                        long long ncols, const int64_t* device_seeds,
                        long long seed_offset,                         cudaStream_t stream);
void ts_pub_launch(const int64_t* x, int64_t* out, long long half, int k,
                   unsigned long long seed, long long cmul, int k2,
                   unsigned long long seed2, const int64_t* device_seeds,
                   long long seed_offset, cudaStream_t stream);

static void check_stack(const torch::Tensor& x, int64_t k) {
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kInt64 && x.is_contiguous(),
                "ts: CUDA contiguous int64 share stack required");
    TORCH_CHECK(x.size(0) % 2 == 0, "share stack dim must be even");
    TORCH_CHECK(k >= 1 && k <= 62, "ts: 1 <= k <= 62");
}

static const int64_t* checked_device_seeds(
        const c10::optional<torch::Tensor>& seeds, const torch::Tensor& x,
        int64_t offset, int64_t count) {
    if (!seeds.has_value()) return nullptr;
    const auto& s = seeds.value();
    TORCH_CHECK(s.is_cuda() && s.dtype() == torch::kInt64
                && s.is_contiguous() && s.dim() == 1,
                "device_seeds must be a contiguous 1D int64 CUDA tensor");
    TORCH_CHECK(s.get_device() == x.get_device(),
                "device_seeds must be on the same CUDA device as x");
    TORCH_CHECK(offset >= 0 && count >= 1 && offset + count <= s.numel(),
                "device seed range is outside device_seeds");
    return s.data_ptr<int64_t>();
}

static torch::Tensor ts_trunc(torch::Tensor x, int64_t k, int64_t mode,
                              int64_t seed,
                              c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                              int64_t seed_offset = 0) {
    check_stack(x, k);
    TORCH_CHECK(mode >= 0 && mode <= 3, "ts: mode 0..3");
    auto out = torch::empty_like(x);
    long long half = x.numel() / 2;
    const int64_t* seed_ptr = checked_device_seeds(
        device_seeds, x, seed_offset, 1);
    ts_apply_launch(x.data_ptr<int64_t>(), out.data_ptr<int64_t>(), half,
                    (int)k, (int)mode, (unsigned long long)seed,
                    seed_ptr, seed_offset,
                    at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// Truncation, bias, and residual
static torch::Tensor ts_ep(torch::Tensor x, int64_t k, int64_t mode,
                           int64_t seed, c10::optional<torch::Tensor> bias,
                           c10::optional<torch::Tensor> res, int64_t ncols,
                           c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                           int64_t seed_offset = 0) {
    check_stack(x, k);
    TORCH_CHECK(k <= 29 && mode >= 0 && mode <= 3, "ts_ep: k <= 29, mode 0..3");
    long long half = x.numel() / 2;
    const int64_t* bp = nullptr;
    const int64_t* rp = nullptr;
    if (bias.has_value()) {
        auto& bt = bias.value();
        TORCH_CHECK(bt.is_cuda() && bt.dtype() == torch::kInt64 &&
                    bt.is_contiguous());
        TORCH_CHECK(ncols > 0 && bt.numel() == ncols && half % ncols == 0,
                    "bias must be [ncols] with ncols dividing half");
        bp = bt.data_ptr<int64_t>();
    }
    if (res.has_value()) {
        auto& rt = res.value();
        TORCH_CHECK(rt.is_cuda() && rt.dtype() == torch::kInt64 &&
                    rt.is_contiguous());
        TORCH_CHECK(rt.numel() == x.numel(), "res must match the share stack");
        rp = rt.data_ptr<int64_t>();
    }
    auto out = torch::empty_like(x);
    const int64_t* seed_ptr = checked_device_seeds(
        device_seeds, x, seed_offset, 1);
    ts_apply_ep_launch(x.data_ptr<int64_t>(), out.data_ptr<int64_t>(), half,
                       (int)k, (int)mode, (unsigned long long)seed, bp, rp,
                       (long long)(ncols > 0 ? ncols : 1),
                       seed_ptr, seed_offset,
                       at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// Truncation of an attention product
static torch::Tensor ts_pub(torch::Tensor x, int64_t k, int64_t seed,
                            int64_t cmul, int64_t div2, int64_t seed2,
                            c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                            int64_t seed_offset = 0, bool inplace = false) {
    check_stack(x, k);
    int k2 = 0;
    if (div2 > 1) {
        TORCH_CHECK((div2 & (div2 - 1)) == 0, "ts_pub: div2 must be a power of two");
        while ((1LL << k2) < div2) ++k2;
    }
    TORCH_CHECK(k <= 29 && k2 <= 29, "ts_pub: divisors up to 2^29");
    auto out = inplace ? x : torch::empty_like(x);
    long long half = x.numel() / 2;
    const int64_t* seed_ptr = checked_device_seeds(
        device_seeds, x, seed_offset, (cmul && k2 > 0) ? 2 : 1);
    ts_pub_launch(x.data_ptr<int64_t>(), out.data_ptr<int64_t>(), half, (int)k,
                  (unsigned long long)seed, (long long)cmul, k2,
                  (unsigned long long)seed2, seed_ptr, seed_offset,
                  at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    MASKEDML_AES_ROOT_PYBIND(m);
    m.def("ts_trunc", &ts_trunc, "truncation",
          py::arg("x"), py::arg("k"), py::arg("mode"), py::arg("seed"),
          py::arg("device_seeds") = c10::nullopt, py::arg("seed_offset") = 0);
    m.def("ts_ep", &ts_ep,
          "truncation, bias, and residual",
          py::arg("x"), py::arg("k"), py::arg("mode"), py::arg("seed"),
          py::arg("bias") = c10::nullopt, py::arg("res") = c10::nullopt,
          py::arg("ncols") = 0, py::arg("device_seeds") = c10::nullopt,
          py::arg("seed_offset") = 0);
    m.def("ts_pub", &ts_pub,
          "truncation of an attention product",
          py::arg("x"), py::arg("k"), py::arg("seed"), py::arg("cmul"),
          py::arg("div2"), py::arg("seed2"),
          py::arg("device_seeds") = c10::nullopt, py::arg("seed_offset") = 0,
          py::arg("inplace") = false);
}
