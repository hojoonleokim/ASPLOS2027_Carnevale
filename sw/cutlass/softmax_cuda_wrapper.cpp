#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <vector>
#include "aes_root.h"

void softmax_normalize_launch(const int64_t* exp_vals, const int64_t* rec,
                              int64_t* out, long long P, long long Sk, long long S,
                              unsigned long long seed,
                              const int64_t* device_seeds, long long seed_offset,
                              cudaStream_t stream);
void softmax_exp_sum_masked_launch(const int64_t* x, const int64_t* mx,
                                   const int64_t* am,
                                   int64_t* exp_vals, int64_t* sum,
                                   long long P, long long Sk, int T, long long S,
                                   long long cthr, int nbits, int lanes,
                                   int rounds, int preshift, bool tree,
                                   long long hS, long long mq, long long past_q,
                                   unsigned long long seed_ltz,
                                   unsigned long long seed_exp, bool causal,
                                   const int64_t* starts,
                                   const int64_t* device_seeds,
                                   long long seed_offset,
                                   cudaStream_t stream,
                                   int64_t* part_sum = nullptr);

void softmax_bert128_fused_launch(
    const int64_t* x, int64_t* exp_vals, int64_t* rec,
    long long P, int T, long long S, long long cthr,
    int amax_nbits, int amax_rounds, int amax_preshift,
    int sm_nbits, int sm_rounds, int sm_preshift,
    int lanes, bool tree,
    long long KC, long long K3, long long K2, long long K1, long long K0,
    int log2S, int newton, long long rnd,
    const unsigned long long* seeds30,
    const int64_t* device_seeds, long long seed_offset,
    cudaStream_t stream);

torch::Tensor softmax_normalize(torch::Tensor exp_vals, torch::Tensor rec,
                                int64_t S, int64_t seed,
                                c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                                int64_t seed_offset = 0) {
    TORCH_CHECK(exp_vals.dtype() == torch::kInt64 && rec.dtype() == torch::kInt64,
                "softmax_normalize expects int64");
    TORCH_CHECK(exp_vals.is_cuda() && rec.is_cuda(), "softmax_normalize expects CUDA tensors");
    TORCH_CHECK(exp_vals.dim() == 2, "softmax_normalize expects a 2D tensor");
    auto ec = exp_vals.contiguous();
    auto rc = rec.contiguous();
    long long twoP = ec.size(0);
    TORCH_CHECK(twoP % 2 == 0, "dim0 must be even (doubled batch)");
    TORCH_CHECK(rc.device() == ec.device() && rc.numel() == twoP,
                "softmax_normalize expects rec [2P, 1] on the device of exp_vals");
    long long P = twoP / 2;
    long long Sk = ec.size(1);
    auto out = torch::empty_like(ec);
    const int64_t* seed_ptr = nullptr;
    if (device_seeds.has_value()) {
        const auto& seeds = *device_seeds;
        TORCH_CHECK(seeds.dtype() == torch::kInt64 && seeds.is_cuda() &&
                    seeds.is_contiguous(),
                    "device_seeds must be a contiguous CUDA int64 tensor");
        TORCH_CHECK(seeds.device() == ec.device(),
                    "device_seeds must be on the same CUDA device as exp_vals");
        TORCH_CHECK(seed_offset >= 0 && seed_offset < seeds.numel(),
                    "device seed offset is out of range");
        seed_ptr = seeds.data_ptr<int64_t>();
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    softmax_normalize_launch(ec.data_ptr<int64_t>(), rc.data_ptr<int64_t>(),
                             out.data_ptr<int64_t>(), P, Sk, (long long)S,
                             (unsigned long long)seed, seed_ptr,
                             (long long)seed_offset, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> softmax_exp_sum_masked(
    torch::Tensor x, torch::Tensor mx, int64_t T, int64_t S, int64_t cthr,
    int64_t nbits, bool bitpack, int64_t preshift, int64_t seed_ltz,
    int64_t seed_exp, bool tree, c10::optional<torch::Tensor> am, int64_t hS,
    int64_t mq = 1, bool causal = false,
    c10::optional<torch::Tensor> starts = c10::nullopt,
    c10::optional<torch::Tensor> device_seeds = c10::nullopt,
    int64_t seed_offset = 0,
    int64_t past_q = -1, bool inplace = false) {
  TORCH_CHECK(x.dtype() == torch::kInt64 && mx.dtype() == torch::kInt64,
              "softmax_exp_sum_masked expects int64");
  TORCH_CHECK(x.is_cuda() && mx.is_cuda(),
              "softmax_exp_sum_masked expects CUDA tensors");
  TORCH_CHECK(x.dim() == 2 && mx.dim() == 2,
              "softmax_exp_sum_masked expects 2D tensors");
  TORCH_CHECK(nbits == 8 || nbits == 16 || nbits == 32 || nbits == 64,
              "nbits must be 8/16/32/64");
  TORCH_CHECK(preshift >= 0 && preshift < 64, "preshift must be in [0, 64)");
  auto xc = x.contiguous();
  auto mc = mx.contiguous();
  long long twoP = xc.size(0);
  TORCH_CHECK(twoP % 2 == 0, "dim0 must be even (doubled batch)");
  long long P = twoP / 2;
  long long Sk = xc.size(1);
  TORCH_CHECK(mc.size(0) == twoP && mc.size(1) == 1,
              "softmax_exp_sum_masked expects mx of shape [2P, 1]");
  torch::Tensor amc;
  const int64_t *am_ptr = nullptr;
  if (am.has_value()) {
    amc = am->contiguous();
    TORCH_CHECK(amc.dtype() == torch::kInt64 && amc.is_cuda() &&
                    amc.dim() == 2 && amc.size(1) == Sk,
                "softmax_exp_sum_masked expects am [2B*mq, Sk]");
    TORCH_CHECK(mq >= 1 && hS > 0 && P % hS == 0 && hS % mq == 0 &&
                    amc.size(0) == 2 * (P / hS) * mq,
                "softmax_exp_sum_masked: am rows must be 2 * (P / hS) * mq");
    am_ptr = amc.data_ptr<int64_t>();
  }
  int lanes = (bitpack && nbits < 64) ? (int)(64 / nbits) : 1;
  int rounds = (nbits == 32) ? 5 : (nbits == 8) ? 3 : 4;
  torch::Tensor stc;
  const int64_t *st_ptr = nullptr;
  if (starts.has_value() && causal) {
    stc = starts->contiguous();
    TORCH_CHECK(stc.dtype() == torch::kInt64 && stc.is_cuda() &&
                    stc.dim() == 1 && hS > 0 && stc.size(0) == P / hS,
                "softmax_exp_sum_masked expects starts int64 [P / hS]");
    st_ptr = stc.data_ptr<int64_t>();
  }
  if (causal && am_ptr == nullptr) {
    TORCH_CHECK(mq >= 1 && hS > 0 && P % hS == 0 && hS % mq == 0,
                "softmax_exp_sum_masked: causal without am "
                "needs coherent (hS, mq)");
  }
  TORCH_CHECK(!inplace || x.is_contiguous(),
              "inplace exp_sum requires contiguous scores");
  auto exp_vals = inplace ? xc : torch::empty_like(xc);
  auto sum = torch::empty({twoP, 1}, xc.options());
  torch::Tensor part_sum;
  int64_t *part_sum_ptr = nullptr;
  if (!causal && lanes == 1 && P > 0 && P <= 64 && Sk >= 512 &&
      st_ptr == nullptr) {
    part_sum = torch::empty({twoP, 32}, xc.options());
    part_sum_ptr = part_sum.data_ptr<int64_t>();
  }
  const int64_t *seed_ptr = nullptr;
  if (device_seeds.has_value()) {
    const auto &seeds = *device_seeds;
    TORCH_CHECK(seeds.dtype() == torch::kInt64 && seeds.is_cuda() &&
                    seeds.is_contiguous(),
                "device_seeds must be a contiguous CUDA int64 tensor");
    TORCH_CHECK(seeds.device() == xc.device(),
                "device_seeds must be on the same CUDA device as x");
    TORCH_CHECK(seed_offset >= 0 && seed_offset + 2 <= seeds.numel(),
                "device_seeds does not contain the two requested seeds");
    seed_ptr = seeds.data_ptr<int64_t>();
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  softmax_exp_sum_masked_launch(
      xc.data_ptr<int64_t>(), mc.data_ptr<int64_t>(), am_ptr,
      exp_vals.data_ptr<int64_t>(), sum.data_ptr<int64_t>(), P, Sk, (int)T,
      (long long)S, (long long)cthr, (int)nbits, lanes, rounds, (int)preshift,
      tree, (long long)hS, (long long)mq, (long long)past_q,
      (unsigned long long)seed_ltz, (unsigned long long)seed_exp, causal,
      st_ptr, seed_ptr, (long long)seed_offset, stream,
      part_sum_ptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {exp_vals, sum};
}

std::vector<torch::Tensor> softmax_bert128_fused(
    torch::Tensor x, int64_t T, int64_t S, int64_t cthr,
    int64_t amax_nbits, int64_t amax_preshift,
    int64_t sm_nbits, int64_t sm_preshift,
    bool tree,
    int64_t KC, int64_t K3, int64_t K2, int64_t K1, int64_t K0,
    int64_t log2S, int64_t newton, int64_t rnd,
    std::vector<int64_t> seeds30,
    c10::optional<torch::Tensor> device_seeds = c10::nullopt,
    int64_t seed_offset = 0) {
  TORCH_CHECK(x.dtype() == torch::kInt64 && x.is_cuda() && x.dim() == 2,
              "softmax_bert128_fused expects 2D CUDA int64 [2P, 128]");
  auto xc = x.contiguous();
  long long twoP = xc.size(0);
  TORCH_CHECK(twoP % 2 == 0 && xc.size(1) == 128,
              "softmax_bert128_fused expects [2P, 128]");
  long long P = twoP / 2;
  TORCH_CHECK(seeds30.size() == 30, "softmax_bert128_fused expects 30 seeds");
  unsigned long long sd[30];
  for (int i = 0; i < 30; ++i) sd[i] = (unsigned long long)seeds30[i];
  const int64_t* seed_ptr = nullptr;
  if (device_seeds.has_value()) {
    const auto& sb = *device_seeds;
    TORCH_CHECK(sb.dtype() == torch::kInt64 && sb.is_cuda() && sb.is_contiguous() &&
                seed_offset >= 0 && seed_offset + 30 <= sb.numel(),
                "invalid device_seeds for softmax_bert128_fused");
    seed_ptr = sb.data_ptr<int64_t>();
  }
  int lanes = 1;
  int amax_rounds = (amax_nbits == 32) ? 5 : (amax_nbits == 8) ? 3 : 4;
  int sm_rounds = (sm_nbits == 32) ? 5 : (sm_nbits == 8) ? 3 : 4;
  auto exp_vals = torch::empty_like(xc);
  auto rec = torch::empty({twoP, 1}, xc.options());
  auto stream = at::cuda::getCurrentCUDAStream();
  softmax_bert128_fused_launch(
      xc.data_ptr<int64_t>(), exp_vals.data_ptr<int64_t>(), rec.data_ptr<int64_t>(),
      P, (int)T, (long long)S, (long long)cthr,
      (int)amax_nbits, amax_rounds, (int)amax_preshift,
      (int)sm_nbits, sm_rounds, (int)sm_preshift,
      lanes, tree,
      (long long)KC, (long long)K3, (long long)K2, (long long)K1, (long long)K0,
      (int)log2S, (int)newton, (long long)rnd,
      sd, seed_ptr, (long long)seed_offset, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {exp_vals, rec};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  MASKEDML_AES_ROOT_PYBIND(m);
    m.def("softmax_normalize", &softmax_normalize, "exponential functions times the reciprocal of their sum",
          py::arg("exp_vals"), py::arg("rec"), py::arg("S"), py::arg("seed"),
          py::arg("device_seeds") = py::none(), py::arg("seed_offset") = 0);
    m.def("softmax_exp_sum_masked", &softmax_exp_sum_masked,
          "exponential functions and sum of each row", py::arg("x"),
          py::arg("mx"), py::arg("T"), py::arg("S"), py::arg("cthr"),
          py::arg("nbits"), py::arg("bitpack"), py::arg("preshift"),
          py::arg("seed_ltz"), py::arg("seed_exp"), py::arg("tree") = true,
          py::arg("am") = py::none(), py::arg("hS") = 0, py::arg("mq") = 1,
          py::arg("causal") = false, py::arg("starts") = py::none(),
          py::arg("device_seeds") = py::none(),
          py::arg("seed_offset") = 0, py::arg("past_q") = -1,
          py::arg("inplace") = false);
    m.def("softmax_bert128_fused", &softmax_bert128_fused,
          "maximum, exponential functions, sum, and reciprocal of short rows",
          py::arg("x"), py::arg("T"), py::arg("S"), py::arg("cthr"),
          py::arg("amax_nbits"), py::arg("amax_preshift"),
          py::arg("sm_nbits"), py::arg("sm_preshift"),
          py::arg("tree"),
          py::arg("KC"), py::arg("K3"), py::arg("K2"), py::arg("K1"), py::arg("K0"),
          py::arg("log2S"), py::arg("newton"), py::arg("rnd"),
          py::arg("seeds30"),
          py::arg("device_seeds") = py::none(), py::arg("seed_offset") = 0);
}
