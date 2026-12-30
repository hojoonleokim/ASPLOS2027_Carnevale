#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include "aes_root.h"

void rope_fused_launch(const int64_t* x, const int64_t* cs, const int64_t* sn,
                       int64_t* out, long long total,
                       long long H, long long S, long long D,
                       long long sx0, long long sx1, long long sx2,
                       long long sx3, long long C, long long div,
                       unsigned long long seed,
                       const int64_t* device_seeds, long long seed_offset,
                       cudaStream_t stream);
void pubmul_div_launch(const int64_t* x, const int64_t* g, int64_t* out,
                       long long total, long long gn, long long div,
                       unsigned long long seed,
                       const int64_t* device_seeds, long long seed_offset,
                       cudaStream_t stream);

static void check_i64_cuda(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.dtype() == torch::kInt64, name, " expects int64");
    TORCH_CHECK(t.is_cuda(), name, " expects a CUDA tensor");
}

torch::Tensor rope_fused(torch::Tensor x, torch::Tensor cs, torch::Tensor sn,
                         int64_t div,
                         int64_t seed = 0,
                         c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                         int64_t seed_offset = 0) {
    check_i64_cuda(x, "rope_fused");
    check_i64_cuda(cs, "rope_fused");
    check_i64_cuda(sn, "rope_fused");
    TORCH_CHECK(x.dim() == 4, "rope_fused expects x [2B, H, S, D]");
    long long B2 = x.size(0), H = x.size(1), S = x.size(2), D = x.size(3);
    TORCH_CHECK(D % 2 == 0, "rope_fused: D must be even");
    TORCH_CHECK(div >= 2 && div <= (1LL << 29) && (div & (div - 1)) == 0, "rope_fused: div must be a power of two, 2 to 2^29");
    TORCH_CHECK(B2 % 2 == 0, "rope_fused expects the [2B, ...] share stack");
    auto cc = cs.contiguous(), sc = sn.contiguous();
    TORCH_CHECK(cc.dim() == 4 && cc.size(1) == 1 && cc.size(2) == S
                && cc.size(3) == D && (cc.size(0) == 1 || cc.size(0) == B2),
                "rope_fused expects cos [1 or 2B, 1, S, D]");
    TORCH_CHECK(sc.sizes() == cc.sizes(), "rope_fused: cos/sin shape mismatch");
    auto out = torch::empty({B2, H, S, D}, x.options());
    const int64_t* seed_ptr = nullptr;
    torch::Tensor seed_buf;
    if (device_seeds.has_value()) {
        seed_buf = *device_seeds;
        check_i64_cuda(seed_buf, "device_seeds");
        TORCH_CHECK(seed_buf.is_contiguous(), "device_seeds must be contiguous");
        TORCH_CHECK(seed_buf.device() == x.device(),
                    "device_seeds must be on the same CUDA device as x");
        TORCH_CHECK(seed_offset >= 0 && seed_offset < seed_buf.numel(),
                    "device seed offset is out of range");
        seed_ptr = seed_buf.data_ptr<int64_t>();
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    rope_fused_launch(x.data_ptr<int64_t>(), cc.data_ptr<int64_t>(),
                      sc.data_ptr<int64_t>(), out.data_ptr<int64_t>(),
                      B2 * H * S * D, H, S, D,
                      x.stride(0), x.stride(1), x.stride(2), x.stride(3),
                      cc.size(0), div, (unsigned long long)seed,
                      seed_ptr, (long long)seed_offset, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor pubmul_div(torch::Tensor x, torch::Tensor g, int64_t div,
                         int64_t seed = 0,
                         c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                         int64_t seed_offset = 0) {
    check_i64_cuda(x, "pubmul_div");
    check_i64_cuda(g, "pubmul_div");
    TORCH_CHECK(x.is_contiguous(), "pubmul_div expects contiguous x");
    TORCH_CHECK(div >= 2 && div <= (1LL << 29) && (div & (div - 1)) == 0, "pubmul_div: div must be a power of two, 2 to 2^29");
    TORCH_CHECK(x.dim() >= 2 && x.size(0) % 2 == 0,
                "pubmul_div expects the [2B, ...] share stack");
    auto gc = g.contiguous();
    TORCH_CHECK(gc.numel() == x.size(x.dim() - 1),
                "pubmul_div: g must match x's last dim");
    auto out = torch::empty_like(x);
    const int64_t* seed_ptr = nullptr;
    torch::Tensor seed_buf;
    if (device_seeds.has_value()) {
        seed_buf = *device_seeds;
        check_i64_cuda(seed_buf, "device_seeds");
        TORCH_CHECK(seed_buf.is_contiguous(), "device_seeds must be contiguous");
        TORCH_CHECK(seed_buf.device() == x.device(),
                    "device_seeds must be on the same CUDA device as x");
        TORCH_CHECK(seed_offset >= 0 && seed_offset < seed_buf.numel(),
                    "device seed offset is out of range");
        seed_ptr = seed_buf.data_ptr<int64_t>();
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    pubmul_div_launch(x.data_ptr<int64_t>(), gc.data_ptr<int64_t>(),
                      out.data_ptr<int64_t>(), x.numel(), gc.numel(), div,
                      (unsigned long long)seed, seed_ptr,
                      (long long)seed_offset, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    MASKEDML_AES_ROOT_PYBIND(m);
    m.def("rope_fused", &rope_fused,
          "rotary embedding",
          py::arg("x"), py::arg("cos"), py::arg("sin"), py::arg("div"), py::arg("seed") = 0,
          py::arg("device_seeds") = py::none(), py::arg("seed_offset") = 0);
    m.def("pubmul_div", &pubmul_div,
          "product with public factors, truncated",
          py::arg("x"), py::arg("g"), py::arg("div"), py::arg("seed") = 0,
          py::arg("device_seeds") = py::none(), py::arg("seed_offset") = 0);
}
