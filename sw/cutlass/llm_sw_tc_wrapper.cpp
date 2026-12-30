#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "aes_root.h"

namespace llmsw {
using u64 = unsigned long long;

void llmsw_set_root_attn_opt(const unsigned int* rk);
void llmsw_set_root_pv_kouter(const unsigned int* rk);

int llmsw_ts_pub_causal_launch(
    const int64_t* x, int64_t* out, const int64_t* starts,
    long long half, int G, int M, int N,
    int k, u64 seed, long long cmul, int k2, u64 seed2,
    const int64_t* device_seeds, long long seed_offset,
    int64_t sentinel, int mode, cudaStream_t stream);

int llmsw_pv_kouter_exact_launch(
    const int64_t* P, const int64_t* V, int8_t* vp0_pack, int8_t* vp1_pack,
    int64_t* Z, const int64_t* starts,
    long long h, long long G, long long Gk, int M, int K, int N,
    int causal, u64 seed_r, u64 seed_s,
    const int64_t* seedp, int seed_idx, cudaStream_t stream);
int llmsw_qk_kouter_exact_launch(
    const int64_t* Q, const int64_t* K_nm, int8_t* kp0_pack, int8_t* kp1_pack,
    int64_t* Z, const int64_t* starts,
    long long h, long long G, long long Gk, int M, int K, int N,
    int causal, u64 seed_r, u64 seed_s,
    const int64_t* seedp, int seed_idx, cudaStream_t stream);

}  // namespace llmsw

void maskedml_aes_set_root(const unsigned int* rk) {
  llmsw::llmsw_set_root_attn_opt(rk);
  llmsw::llmsw_set_root_pv_kouter(rk);
}

namespace {
static const int64_t* opt_i64_ptr(const c10::optional<torch::Tensor>& t, const torch::Tensor& like,
                                  int64_t n, int64_t first = 0) {
  if (!t.has_value() || t->numel() == 0) return nullptr;
  TORCH_CHECK(t->device() == like.device() && t->dtype() == torch::kInt64 && t->is_contiguous());
  TORCH_CHECK(first >= 0 && first + n <= t->numel(), "too few seeds or starts");
  return t->data_ptr<int64_t>();
}

}  // namespace

static torch::Tensor ts_pub_causal(
    torch::Tensor x, int64_t k, int64_t seed, int64_t cmul, int64_t div2,
    int64_t seed2, int64_t G, int64_t M, int64_t N, int64_t sentinel,
    c10::optional<torch::Tensor> starts = c10::nullopt,
    c10::optional<torch::Tensor> device_seeds = c10::nullopt,
    int64_t seed_offset = 0, bool inplace = true, int64_t mode = 2) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kInt64 && x.is_contiguous());
  int k2 = 0;
  if (div2 > 1) {
    TORCH_CHECK((div2 & (div2 - 1)) == 0);
    while ((1LL << k2) < div2) ++k2;
  }
  const long long half = x.numel() / 2;
  TORCH_CHECK(G > 0 && M > 0 && N > 0 && half % (G * M * N) == 0);
  auto out = inplace ? x : torch::empty_like(x);
  int rc = llmsw::llmsw_ts_pub_causal_launch(
      x.data_ptr<int64_t>(), out.data_ptr<int64_t>(), opt_i64_ptr(starts, x, half / (G * M * N)),
      half, static_cast<int>(G), static_cast<int>(M), static_cast<int>(N),
      static_cast<int>(k), static_cast<llmsw::u64>(seed), cmul, k2,
      static_cast<llmsw::u64>(seed2), opt_i64_ptr(device_seeds, x, 1, seed_offset), seed_offset,
      sentinel, static_cast<int>(mode), at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(rc == 0, "ts_pub_causal launch failed rc=", rc);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

static torch::Tensor pv_kouter_exact(
    torch::Tensor P, torch::Tensor V, int64_t seed_r, int64_t seed_s,
    c10::optional<torch::Tensor> device_seeds = c10::nullopt,
    int64_t seed_offset = 0, int64_t causal = 2,
    c10::optional<torch::Tensor> starts = c10::nullopt) {
  TORCH_CHECK(P.is_cuda() && V.is_cuda() && P.dtype() == torch::kInt64 && V.dtype() == torch::kInt64);
  TORCH_CHECK(P.dim() == 4 && V.dim() == 4 && P.is_contiguous() && V.is_contiguous());
  const long long h = P.size(0) / 2, G = P.size(1), M = P.size(2), K = P.size(3);
  const long long Gk = V.size(1), N = V.size(3);
  const size_t vp_bytes = static_cast<size_t>(h * Gk) * static_cast<size_t>(N / 32) *
                          static_cast<size_t>(K / 32) * 8192ULL;
  auto vp0 = torch::empty({static_cast<int64_t>(vp_bytes)}, P.options().dtype(torch::kInt8));
  auto vp1 = torch::empty({static_cast<int64_t>(vp_bytes)}, P.options().dtype(torch::kInt8));
  auto Z   = torch::empty({2 * h * G, M, N}, P.options());
  int rc = llmsw::llmsw_pv_kouter_exact_launch(
      P.data_ptr<int64_t>(), V.data_ptr<int64_t>(),
      vp0.data_ptr<int8_t>(), vp1.data_ptr<int8_t>(), Z.data_ptr<int64_t>(),
      opt_i64_ptr(starts, P, h * G), h, G, Gk, static_cast<int>(M), static_cast<int>(K),
      static_cast<int>(N), static_cast<int>(causal),
      static_cast<llmsw::u64>(seed_r), static_cast<llmsw::u64>(seed_s),
      opt_i64_ptr(device_seeds, P, 2, seed_offset), static_cast<int>(seed_offset),
      at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(rc == 0, "pv_kouter_exact launch failed rc=", rc);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return Z;
}

static torch::Tensor qk_kouter_exact(
    torch::Tensor Q, torch::Tensor K_nm, int64_t seed_r, int64_t seed_s,
    c10::optional<torch::Tensor> device_seeds = c10::nullopt,
    int64_t seed_offset = 0, int64_t causal = 1,
    c10::optional<torch::Tensor> starts = c10::nullopt) {
  TORCH_CHECK(Q.is_cuda() && K_nm.is_cuda() && Q.dtype() == torch::kInt64 && K_nm.dtype() == torch::kInt64);
  TORCH_CHECK(Q.dim() == 4 && K_nm.dim() == 4 && Q.is_contiguous() && K_nm.is_contiguous());
  const long long h = Q.size(0) / 2, G = Q.size(1), M = Q.size(2), K = Q.size(3);
  const long long Gk = K_nm.size(1), N = K_nm.size(2);
  TORCH_CHECK(K_nm.size(0) == 2 * h && K_nm.size(3) == K,
              "qk_kouter_exact: K_nm shape mismatch");
  const size_t kp_bytes = static_cast<size_t>(h * Gk) * static_cast<size_t>(N / 32) *
                          static_cast<size_t>(K / 32) * 8192ULL;
  auto kp0 = torch::empty({static_cast<int64_t>(kp_bytes)}, Q.options().dtype(torch::kInt8));
  auto kp1 = torch::empty({static_cast<int64_t>(kp_bytes)}, Q.options().dtype(torch::kInt8));
  auto Z   = torch::empty({2 * h * G, M, N}, Q.options());
  int rc = llmsw::llmsw_qk_kouter_exact_launch(
      Q.data_ptr<int64_t>(), K_nm.data_ptr<int64_t>(),
      kp0.data_ptr<int8_t>(), kp1.data_ptr<int8_t>(), Z.data_ptr<int64_t>(),
      opt_i64_ptr(starts, Q, h * G), h, G, Gk, static_cast<int>(M), static_cast<int>(K),
      static_cast<int>(N), static_cast<int>(causal),
      static_cast<llmsw::u64>(seed_r), static_cast<llmsw::u64>(seed_s),
      opt_i64_ptr(device_seeds, Q, 2, seed_offset), static_cast<int>(seed_offset),
      at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(rc == 0, "qk_kouter_exact launch failed rc=", rc);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return Z;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  MASKEDML_AES_ROOT_PYBIND(m);
  m.def("ts_pub_causal", &ts_pub_causal,
        py::arg("x"), py::arg("k"), py::arg("seed"), py::arg("cmul"), py::arg("div2"),
        py::arg("seed2"), py::arg("G"), py::arg("M"), py::arg("N"), py::arg("sentinel"),
        py::arg("starts") = py::none(), py::arg("device_seeds") = py::none(),
        py::arg("seed_offset") = 0, py::arg("inplace") = true, py::arg("mode") = 2);
  m.def("pv_kouter_exact", &pv_kouter_exact,
        py::arg("P"), py::arg("V"), py::arg("seed_r"), py::arg("seed_s"),
        py::arg("device_seeds") = py::none(), py::arg("seed_offset") = 0,
        py::arg("causal") = 2, py::arg("starts") = py::none());
  m.def("qk_kouter_exact", &qk_kouter_exact,
        py::arg("Q"), py::arg("K_nm"), py::arg("seed_r"), py::arg("seed_s"),
        py::arg("device_seeds") = py::none(), py::arg("seed_offset") = 0,
        py::arg("causal") = 1, py::arg("starts") = py::none());
}
