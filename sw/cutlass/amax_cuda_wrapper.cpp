#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <vector>
#include "aes_root.h"

int amax_cuda_optin_smem();
void amax_cuda_launch(const int64_t* x, const int64_t* am, int64_t* out,
                      long long P, long long Sk, int steps,
                      int nbits, int lanes, int rounds, int preshift,
                      long long hS, long long mq,
                      const unsigned long long* seeds,
                      cudaStream_t stream,
                      const int64_t* seedp, int seed_base, bool causal,
                      int64_t* scratch = nullptr);

static int64_t amax_max_sk() {
    return (amax_cuda_optin_smem() >= 139264) ? 8192 : 4096;
}

torch::Tensor amax_fused(torch::Tensor x, int64_t nbits, bool bitpack,
                         int64_t preshift, std::vector<int64_t> seeds,
                         bool tree, c10::optional<torch::Tensor> am,
                         int64_t hS, int64_t mq = 1,
        std::optional<torch::Tensor> seeds_dev = std::nullopt,
        int64_t seed_base = 0, bool causal = false) {
    TORCH_CHECK(x.dtype() == torch::kInt64, "amax_fused expects int64");
    TORCH_CHECK(x.is_cuda(), "amax_fused expects a CUDA tensor");
    TORCH_CHECK(x.dim() == 2, "amax_fused expects a 2D [2P, Sk] tensor");
    TORCH_CHECK(tree, "amax_fused computes the comparison as a tree");
    TORCH_CHECK((nbits == 32 && !bitpack) || ((nbits == 8 || nbits == 32) && bitpack && !am.has_value() && !causal),
                "amax_fused: 32 bits, or 8 or 32 packed bits without a mask");
    TORCH_CHECK(preshift >= 0 && preshift < 64, "preshift must be in [0, 64)");
    auto xc = x.contiguous();
    long long twoP = xc.size(0);
    TORCH_CHECK(twoP % 2 == 0, "dim0 must be even (doubled batch)");
    long long P = twoP / 2;
    long long Sk = xc.size(1);
    const long long max_sk = (long long)amax_max_sk();
    TORCH_CHECK(Sk >= 2 && Sk <= max_sk && (Sk & (Sk - 1)) == 0,
                "amax_fused expects a power-of-two Sk in [2, ", max_sk, "]");
    int steps = 0;
    while ((1LL << steps) < Sk) steps++;
    TORCH_CHECK((int64_t)seeds.size() == 2 * steps,
                "amax_fused expects 2*log2(Sk) seeds");
    torch::Tensor amc;
    const int64_t* am_ptr = nullptr;
    if (am.has_value()) {
        amc = am->contiguous();
        TORCH_CHECK(amc.dtype() == torch::kInt64 && amc.is_cuda() && amc.dim() == 2 &&
                    amc.size(1) == Sk, "amax_fused expects am [2B*mq, Sk]");
        TORCH_CHECK(mq >= 1 && hS > 0 && P % hS == 0 && hS % mq == 0 &&
                    amc.size(0) == 2 * (P / hS) * mq,
                    "amax_fused: am rows must be 2 * (P / hS) * mq");
        am_ptr = amc.data_ptr<int64_t>();
    }
    TORCH_CHECK(!seeds_dev.has_value() || (seeds_dev->device() == x.device() && seed_base >= 0 &&
                seed_base + 2 * steps <= seeds_dev->numel()),
                "seeds_dev must contain 2*log2(Sk) seeds, on the device of x");
    int lanes = bitpack ? (int)(64 / nbits) : 1;
    int rounds = (nbits == 32) ? 5 : 3;
    auto out = torch::empty({twoP, 1}, xc.options());
    torch::Tensor scratch;
    int64_t* scratch_ptr = nullptr;
    if (!causal && lanes == 1 && P > 0 && P <= 64 && Sk >= 1024) {
        scratch = torch::empty({twoP, 8}, xc.options());
        scratch_ptr = scratch.data_ptr<int64_t>();
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    static_assert(sizeof(unsigned long long) == sizeof(int64_t), "u64/int64 size");
    amax_cuda_launch(xc.data_ptr<int64_t>(), am_ptr, out.data_ptr<int64_t>(),
                     P, Sk, steps, (int)nbits, lanes, rounds, (int)preshift,
                     (long long)hS, (long long)mq,
                     reinterpret_cast<const unsigned long long*>(seeds.data()),
                     stream,
                     seeds_dev.has_value() ? seeds_dev->data_ptr<int64_t>() : nullptr,
                     (int)seed_base, causal, scratch_ptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  MASKEDML_AES_ROOT_PYBIND(m);
    m.def("amax_max_sk", &amax_max_sk, "longest row that fits the shared memory of the GPU");
    m.def("amax_fused", &amax_fused, "maximum of each row",
          py::arg("x"), py::arg("nbits"), py::arg("bitpack"), py::arg("preshift"),
          py::arg("seeds"), py::arg("tree") = true,
          py::arg("am") = py::none(), py::arg("hS") = 0, py::arg("mq") = 1,
          py::arg("seeds_dev") = py::none(), py::arg("seed_base") = 0,
          py::arg("causal") = false);
}
