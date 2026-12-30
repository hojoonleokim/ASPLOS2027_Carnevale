#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include "aes_root.h"

void argmax_level1_launch(const int64_t* x, int64_t* pv, int64_t* pi,
                          long long B, long long V, long long CHUNK, long long NC,
                          unsigned long long seed_c, unsigned long long seed_m,
                          const int64_t* device_seeds, long long seed_offset,
                          cudaStream_t stream);
void argmax_level2_launch(const int64_t* pv, const int64_t* pi, int64_t* out,
                          long long B, long long V, long long NC, long long NCp,
                          long long L, unsigned long long D,
                          unsigned long long seed_c, unsigned long long seed_m,
                          unsigned long long seed_e,
                          const int64_t* device_seeds, long long seed_offset,
                          cudaStream_t stream);

void argmax_head_launch(const int64_t* x, const int64_t* y, int64_t* out,
                        long long B, long long V, long long CH, long long L,
                        unsigned long long D, long long topk, int has_k,
                        unsigned long long seed_tc, unsigned long long seed_tm,
                        unsigned long long seed_hc, unsigned long long seed_hf,
                        unsigned long long seed_e,
                        const int64_t* device_seeds, long long seed_offset,
                        cudaStream_t stream);

static bool is_pow2(int64_t v) { return v > 0 && (v & (v - 1)) == 0; }

static void argmax_level1(torch::Tensor x, torch::Tensor pv, torch::Tensor pi,
                          int64_t CHUNK, int64_t seed_c, int64_t seed_m,
                          c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                          int64_t seed_offset = 0) {
    TORCH_CHECK(x.is_cuda() && pv.is_cuda() && pi.is_cuda(), "argmax: CUDA tensors required");
    TORCH_CHECK(x.dtype() == torch::kInt64 && pv.dtype() == torch::kInt64
                && pi.dtype() == torch::kInt64, "argmax: int64 required");
    TORCH_CHECK(x.is_contiguous() && pv.is_contiguous() && pi.is_contiguous(),
                "argmax: contiguous required");
    TORCH_CHECK(x.dim() == 2 && pv.dim() == 2 && pi.dim() == 2, "argmax: 2-D required");
    const int64_t B2 = x.size(0), V = x.size(1);
    TORCH_CHECK(B2 >= 2 && B2 % 2 == 0, "argmax: [2B, V] share stack");
    TORCH_CHECK(V >= 1, "argmax: V >= 1");
    TORCH_CHECK(is_pow2(CHUNK) && CHUNK >= 2 && CHUNK <= 2048, "argmax: CHUNK pow2 in [2, 2048]");
    const int64_t NC = (V + CHUNK - 1) / CHUNK;
    TORCH_CHECK(pv.size(0) == B2 && pv.size(1) == NC && pi.size(0) == B2 && pi.size(1) == NC,
                "argmax: partials [2B, NC]");
    const int64_t* seed_ptr = nullptr;
    if (device_seeds.has_value()) {
        const auto& seeds = *device_seeds;
        TORCH_CHECK(seeds.is_cuda() && seeds.dtype() == torch::kInt64 && seeds.is_contiguous(),
                    "device_seeds must be contiguous CUDA int64");
        TORCH_CHECK(seed_offset >= 0 && seed_offset + 2 <= seeds.numel(),
                    "device_seeds does not contain two argmax level-1 seeds");
        seed_ptr = seeds.data_ptr<int64_t>();
    }
    argmax_level1_launch(x.data_ptr<int64_t>(), pv.data_ptr<int64_t>(), pi.data_ptr<int64_t>(),
                         B2 / 2, V, CHUNK, NC, (unsigned long long)seed_c,
                         (unsigned long long)seed_m, seed_ptr, seed_offset,
                         at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static void argmax_level2(torch::Tensor pv, torch::Tensor pi, torch::Tensor out,
                          int64_t V, int64_t L, int64_t D,
                          int64_t seed_c, int64_t seed_m, int64_t seed_e,
                          c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                          int64_t seed_offset = 0) {
    TORCH_CHECK(pv.is_cuda() && pi.is_cuda() && out.is_cuda(), "argmax: CUDA tensors required");
    TORCH_CHECK(pv.dtype() == torch::kInt64 && pi.dtype() == torch::kInt64
                && out.dtype() == torch::kInt64, "argmax: int64 required");
    TORCH_CHECK(pv.is_contiguous() && pi.is_contiguous() && out.is_contiguous(),
                "argmax: contiguous required");
    TORCH_CHECK(pv.dim() == 2 && pi.dim() == 2 && out.dim() == 2, "argmax: 2-D required");
    const int64_t B2 = pv.size(0), NC = pv.size(1);
    TORCH_CHECK(B2 >= 2 && B2 % 2 == 0 && NC >= 1, "argmax: partials [2B, NC]");
    TORCH_CHECK(pi.size(0) == B2 && pi.size(1) == NC, "argmax: pv/pi shape mismatch");
    TORCH_CHECK(out.size(0) == B2 && out.size(1) == 1, "argmax: out [2B, 1]");
    TORCH_CHECK(V >= 1 && L >= 0 && D >= 0, "argmax: V >= 1, L >= 0, D >= 0");
    int64_t NCp = 1;
    while (NCp < NC) NCp <<= 1;
    TORCH_CHECK(NCp <= 2048, "argmax: at most 2048 chunks per row");
    const int64_t* seed_ptr = nullptr;
    if (device_seeds.has_value()) {
        const auto& seeds = *device_seeds;
        TORCH_CHECK(seeds.is_cuda() && seeds.dtype() == torch::kInt64 && seeds.is_contiguous(),
                    "device_seeds must be contiguous CUDA int64");
        TORCH_CHECK(seed_offset >= 0 && seed_offset + 3 <= seeds.numel(),
                    "device_seeds does not contain three argmax level-2 seeds");
        seed_ptr = seeds.data_ptr<int64_t>();
    }
    argmax_level2_launch(pv.data_ptr<int64_t>(), pi.data_ptr<int64_t>(), out.data_ptr<int64_t>(),
                         B2 / 2, V, NC, NCp, L, (unsigned long long)D,
                         (unsigned long long)seed_c, (unsigned long long)seed_m,
                         (unsigned long long)seed_e, seed_ptr, seed_offset,
                         at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static void argmax_head(torch::Tensor x, torch::Tensor y, torch::Tensor out,
                        int64_t CH, int64_t L, int64_t D, int64_t topk,
                        int64_t seed_tc, int64_t seed_tm, int64_t seed_hc,
                        int64_t seed_hf, int64_t seed_e,
                        c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                        int64_t seed_offset = 0) {
    TORCH_CHECK(x.is_cuda() && out.is_cuda(), "argmax_head: CUDA tensors required");
    TORCH_CHECK(x.dtype() == torch::kInt64 && out.dtype() == torch::kInt64,
                "argmax_head: int64 required");
    TORCH_CHECK(x.is_contiguous() && out.is_contiguous(), "argmax_head: contiguous required");
    TORCH_CHECK(x.dim() == 2 && out.dim() == 2, "argmax_head: 2-D required");
    const int64_t B2 = x.size(0), V = x.size(1);
    TORCH_CHECK(B2 >= 2 && B2 % 2 == 0, "argmax_head: [2B, V] share stack");
    TORCH_CHECK(V >= 1 && V <= CH, "argmax_head: 1 <= V <= CH");
    TORCH_CHECK(is_pow2(CH) && CH >= 2 && CH <= 64, "argmax_head: CH pow2 in [2, 64]");
    const bool has_k = y.numel() > 0;
    if (has_k) {
        TORCH_CHECK(y.is_cuda() && y.dtype() == torch::kInt64 && y.is_contiguous()
                    && y.dim() == 1 && y.size(0) == B2 / 2,
                    "argmax_head: y [B] int64 CUDA contiguous");
        TORCH_CHECK(topk >= 1, "argmax_head: topk >= 1");
    }
    TORCH_CHECK(out.size(0) == B2 && out.size(1) == 1 + (has_k ? 1 : 0),
                "argmax_head: out [2B, 1 + has_k]");
    TORCH_CHECK(L >= 0 && D >= 0, "argmax_head: L >= 0, D >= 0");
    const int64_t* seed_ptr = nullptr;
    if (device_seeds.has_value()) {
        const auto& seeds = *device_seeds;
        TORCH_CHECK(seeds.is_cuda() && seeds.dtype() == torch::kInt64 && seeds.is_contiguous(),
                    "device_seeds must be contiguous CUDA int64");
        TORCH_CHECK(seed_offset >= 0 && seed_offset + 5 <= seeds.numel(),
                    "device_seeds does not contain five argmax-head seeds");
        seed_ptr = seeds.data_ptr<int64_t>();
    }
    argmax_head_launch(x.data_ptr<int64_t>(), has_k ? y.data_ptr<int64_t>() : nullptr,
                       out.data_ptr<int64_t>(), B2 / 2, V, CH, L,
                       (unsigned long long)D, topk, has_k ? 1 : 0,
                       (unsigned long long)seed_tc, (unsigned long long)seed_tm,
                       (unsigned long long)seed_hc, (unsigned long long)seed_hf,
                       (unsigned long long)seed_e, seed_ptr, seed_offset,
                       at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    MASKEDML_AES_ROOT_PYBIND(m);
    m.def("argmax_level1", &argmax_level1,
          "winner of each chunk of a row",
          py::arg("x"), py::arg("pv"), py::arg("pi"), py::arg("CHUNK"),
          py::arg("seed_c"), py::arg("seed_m"), py::arg("device_seeds") = py::none(),
          py::arg("seed_offset") = 0);
    m.def("argmax_level2", &argmax_level2,
          "winner of each row",
          py::arg("pv"), py::arg("pi"), py::arg("out"), py::arg("V"), py::arg("L"),
          py::arg("D"), py::arg("seed_c"), py::arg("seed_m"), py::arg("seed_e"),
          py::arg("device_seeds") = py::none(), py::arg("seed_offset") = 0);
    m.def("argmax_head", &argmax_head,
          "argmax of a short row, and whether a label is among the k largest",
          py::arg("x"), py::arg("y"), py::arg("out"), py::arg("CH"), py::arg("L"),
          py::arg("D"), py::arg("topk"), py::arg("seed_tc"), py::arg("seed_tm"),
          py::arg("seed_hc"), py::arg("seed_hf"), py::arg("seed_e"),
          py::arg("device_seeds") = py::none(), py::arg("seed_offset") = 0);
}
