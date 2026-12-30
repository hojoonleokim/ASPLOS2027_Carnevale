#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include "aes_root.h"

void embed_stage_a_launch(const int64_t* i0, const int64_t* i1, int32_t* u,
                          long long M, long long L, long long Kp,
                          unsigned long long seed, long long t_base, int omega,
                          const int64_t* device_seeds, long long seed_offset,
                          cudaStream_t stream);
void embed_stage_b_launch(const int32_t* u,
                          const int64_t* i1,
                          int8_t* limbs, long long M, long long nrows,
                          long long L, long long Kp, long long j0, long long Kc,
                          unsigned long long seed, long long t_base, int NL,
                          int omega,
                          const int64_t* device_seeds, long long seed_offset,
                          cudaStream_t stream);
void embed_lift_launch(const int64_t* o0, const int64_t* o1, int64_t* d0,
                       int64_t* d1, long long M, long long H, int omega,
                       int bits, unsigned long long seed, long long t_base,
                       const int64_t* device_seeds, long long seed_offset,
                       cudaStream_t stream);

static const int64_t* seed_ptr(const c10::optional<torch::Tensor>& seeds,
                               int64_t offset, torch::Device device) {
    if (!seeds.has_value()) return nullptr;
    const auto& s = *seeds;
    TORCH_CHECK(s.is_cuda() && s.dtype() == torch::kInt64 && s.is_contiguous(),
                "device_seeds must be contiguous CUDA int64");
    TORCH_CHECK(s.device() == device && offset >= 0 && offset < s.numel(),
                "device seed device/offset mismatch");
    return s.data_ptr<int64_t>();
}

static void check_omega(int64_t omega, torch::Tensor u) {
    TORCH_CHECK((omega == 16 || omega == 24) && u.dtype() == torch::kInt32, "embed: omega 16 or 24 and an int32 u'");
}

// i0, i1: [M], shares of the token numbers; u: [M, Kp], output
static void embed_stage_a(torch::Tensor i0, torch::Tensor i1, torch::Tensor u,
                          int64_t L, int64_t seed, int64_t t_base, int64_t omega,
                          c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                          int64_t seed_offset = 0) {
    TORCH_CHECK(i0.is_cuda() && i1.is_cuda() && u.is_cuda(), "embed: CUDA tensors required");
    TORCH_CHECK(i0.dtype() == torch::kInt64 && i1.dtype() == torch::kInt64, "embed: int64 required");
    check_omega(omega, u);
    TORCH_CHECK(i0.is_contiguous() && i1.is_contiguous() && u.is_contiguous(),
                "embed: contiguous required");
    TORCH_CHECK(u.dim() == 2 && i0.dim() == 1 && i1.dim() == 1, "embed: u [M,Kp], i0/i1 [M]");
    const int64_t M = u.size(0), Kp = u.size(1);
    TORCH_CHECK(i0.size(0) == M && i1.size(0) == M, "embed: M mismatch");
    TORCH_CHECK(L >= 1 && L <= Kp && Kp % 16 == 0, "embed: 1 <= L <= Kp, Kp % 16 == 0");
    embed_stage_a_launch(i0.data_ptr<int64_t>(), i1.data_ptr<int64_t>(),
                         u.data_ptr<int32_t>(),
                         M, L, Kp, (unsigned long long)seed, t_base, (int)omega,
                         seed_ptr(device_seeds, seed_offset, i0.device()), seed_offset,
                         at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static void embed_lift(torch::Tensor o0, torch::Tensor o1, torch::Tensor d0,
                       torch::Tensor d1, int64_t omega, int64_t bits,
                       int64_t seed, int64_t t_base,
                       c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                       int64_t seed_offset = 0) {
    TORCH_CHECK(o0.is_cuda() && o1.is_cuda() && d0.is_cuda() && d1.is_cuda(),
                "embed_lift: CUDA tensors required");
    TORCH_CHECK(o0.dtype() == torch::kInt64 && o1.dtype() == torch::kInt64
                && d0.dtype() == torch::kInt64 && d1.dtype() == torch::kInt64,
                "embed_lift: int64 required");
    TORCH_CHECK(o0.is_contiguous() && o1.is_contiguous() && d0.is_contiguous()
                && d1.is_contiguous(), "embed_lift: contiguous required");
    TORCH_CHECK(o0.dim() == 2 && o0.sizes() == o1.sizes() && o0.sizes() == d0.sizes()
                && o0.sizes() == d1.sizes(), "embed_lift: four [M, H] planes");
    TORCH_CHECK(omega == 16 || omega == 24, "embed_lift: omega 16 or 24");
    TORCH_CHECK(bits >= 1 && bits <= omega, "embed_lift: 1 <= bits <= omega");
    embed_lift_launch(o0.data_ptr<int64_t>(), o1.data_ptr<int64_t>(),
                      d0.data_ptr<int64_t>(), d1.data_ptr<int64_t>(),
                      o0.size(0), o0.size(1), (int)omega, (int)bits,
                      (unsigned long long)seed, t_base,
                      seed_ptr(device_seeds, seed_offset, o0.device()), seed_offset,
                      at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static void embed_stage_b(torch::Tensor u, torch::Tensor i1, torch::Tensor out,
                          int64_t L, int64_t j0, int64_t seed, int64_t t_base,
                          int64_t nrows, bool emit_limbs, int64_t NL, int64_t omega,
                          c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                          int64_t seed_offset = 0) {
    TORCH_CHECK(u.is_cuda() && i1.is_cuda() && out.is_cuda(), "embed: CUDA tensors required");
    TORCH_CHECK(i1.dtype() == torch::kInt64, "embed: int64 required");
    check_omega(omega, u);
    TORCH_CHECK(emit_limbs && NL >= 2 && NL <= 8, "embed: 2 to 8 limb planes");
    TORCH_CHECK(u.is_contiguous() && i1.is_contiguous() && out.is_contiguous(),
                "embed: contiguous required");
    TORCH_CHECK(u.dim() == 2 && out.dim() == 2, "embed: u [M,Kp], out 2-D");
    const int64_t M = u.size(0), Kp = u.size(1), Kc = out.size(1);
    TORCH_CHECK(i1.size(0) == M, "embed: M mismatch");
    TORCH_CHECK(nrows == M || nrows == 2 * M || (M == 0 && nrows >= 1),
                "embed: nrows must be M or 2M (or any at M == 0)");
    TORCH_CHECK(j0 >= 0 && j0 + Kc <= Kp, "embed: chunk [j0, j0+Kc) inside [0, Kp)");
    TORCH_CHECK(L >= 1 && L <= Kp, "embed: 1 <= L <= Kp");
    TORCH_CHECK(out.dtype() == torch::kInt8 && out.size(0) == NL * nrows,
                "embed: limb out [NL*nrows, Kc] int8");
    TORCH_CHECK(j0 % 16 == 0 && Kc % 16 == 0 && Kp % 16 == 0 && (uintptr_t)out.data_ptr<int8_t>() % 16 == 0,
                "embed: columns in groups of 16");
    embed_stage_b_launch(u.data_ptr<int32_t>(), i1.data_ptr<int64_t>(),
                         out.data_ptr<int8_t>(), M, nrows, L, Kp, j0, Kc,
                         (unsigned long long)seed, t_base, (int)NL, (int)omega,
                         seed_ptr(device_seeds, seed_offset, i1.device()), seed_offset,
                         at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    MASKEDML_AES_ROOT_PYBIND(m);
    m.def("embed_stage_a", &embed_stage_a,
          "masked one-hot vector, rotated by a random offset",
          py::arg("i0"), py::arg("i1"), py::arg("u"), py::arg("L"), py::arg("seed"),
          py::arg("t_base"), py::arg("omega"),
          py::arg("device_seeds") = py::none(), py::arg("seed_offset") = 0);
    m.def("embed_stage_b", &embed_stage_b,
          "shares of the one-hot vector",
          py::arg("u"), py::arg("i1"), py::arg("out"), py::arg("L"), py::arg("j0"),
          py::arg("seed"), py::arg("t_base"), py::arg("nrows"), py::arg("emit_limbs"),
          py::arg("NL"), py::arg("omega"),
          py::arg("device_seeds") = py::none(), py::arg("seed_offset") = 0);
    m.def("embed_lift", &embed_lift,
          "conversion to 64-bit shares",
          py::arg("o0"), py::arg("o1"), py::arg("d0"), py::arg("d1"), py::arg("omega"),
          py::arg("bits"), py::arg("seed"), py::arg("t_base"),
          py::arg("device_seeds") = py::none(), py::arg("seed_offset") = 0);
}
