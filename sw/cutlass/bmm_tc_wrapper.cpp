#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <cstdint>
#include "aes_root.h"

void bmm_tc_pv_hpc_raw_pipeline(
    const int64_t*, const int64_t*, int64_t*, int64_t*, int8_t*, int8_t*,
    int64_t*, int64_t*, long long, long long, long long, long long,
    long long, long long, int, unsigned long long, unsigned long long,
    const int64_t*, int, int, unsigned long long);

namespace {
void check_i64_cuda(const torch::Tensor& t, const char* who) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kInt64, who,
              " expects a CUDA int64 tensor");
}

const int64_t* seed_ptr(const c10::optional<torch::Tensor>& seeds,
                        const torch::Tensor& ref, int64_t offset, int64_t n) {
  if (!seeds.has_value()) return nullptr;
  const auto& s = *seeds;
  TORCH_CHECK(s.is_cuda() && s.scalar_type() == torch::kInt64 &&
                  s.is_contiguous(),
              "device_seeds must be a contiguous CUDA int64 tensor");
  TORCH_CHECK(s.device() == ref.device(),
              "device_seeds must be on the operand device");
  TORCH_CHECK(offset >= 0 && offset + n <= s.numel(),
              "device seed block is outside device_seeds");
  return s.data_ptr<int64_t>();
}

int pow2_rep(long long G, long long Gk, const char* who) {
  TORCH_CHECK(Gk > 0 && G % Gk == 0, who,
              " requires q-heads to be a multiple of kv-heads");
  long long rep = G / Gk;
  TORCH_CHECK((rep & (rep - 1)) == 0, who,
              " needs a power of two of query heads per key head");
  int shift = 0;
  while ((1LL << shift) < rep) ++shift;
  return shift;
}

}  // namespace

torch::Tensor bmm_tc_pv_hpc_raw(
    torch::Tensor x, torch::Tensor v, int64_t seed_r, int64_t seed_s,
    c10::optional<torch::Tensor> device_seeds = c10::nullopt,
    int64_t seed_offset = 0, int64_t ts_k = 0, int64_t seed_t = 0) {
  check_i64_cuda(x, "bmm_tc_pv_hpc_raw");
  check_i64_cuda(v, "bmm_tc_pv_hpc_raw");
  TORCH_CHECK(x.dim() == 4 && x.size(0) % 2 == 0 && x.is_contiguous(),
              "bmm_tc_pv_hpc_raw expects contiguous x [2h,G,M,K]");
  TORCH_CHECK(v.dim() == 4 && v.size(0) == x.size(0) && v.is_contiguous(),
              "bmm_tc_pv_hpc_raw expects contiguous v [2h,Gk,K,N]");
  TORCH_CHECK(x.device() == v.device(), "operands must share a CUDA device");
  const long long h = x.size(0) / 2, G = x.size(1), M = x.size(2), K = x.size(3);
  const long long Gk = v.size(1), N = v.size(3);
  TORCH_CHECK(v.size(2) == K, "bmm_tc_pv_hpc_raw K mismatch");
  TORCH_CHECK(N == 128 && K % 32 == 0 && K <= 16352,
              "bmm_tc_pv_hpc_raw requires N == 128, K % 32 == 0, K <= 16352");
  const int yrepsh = pow2_rep(G, Gk, "bmm_tc_pv_hpc_raw");
  const long long entries = h * G, groups = h * Gk;
  auto opts = x.options();
  auto dV = torch::empty({x.size(0), Gk, N, K}, opts);
  auto dcc = torch::empty({2 * groups * N}, opts);
  auto dAL = torch::empty({2 * entries * M, 8 * K}, opts.dtype(torch::kInt8));
  auto dBL = torch::empty({2 * groups * N, 8 * K}, opts.dtype(torch::kInt8));
  auto zacc = torch::empty({entries * M * N}, opts);
  auto z = torch::empty({2 * entries, M, N}, opts);
  const int64_t* sp = seed_ptr(device_seeds, x, seed_offset, ts_k ? 3 : 2);
  bmm_tc_pv_hpc_raw_pipeline(
      x.data_ptr<int64_t>(), v.data_ptr<int64_t>(), dV.data_ptr<int64_t>(),
      dcc.data_ptr<int64_t>(), dAL.data_ptr<int8_t>(), dBL.data_ptr<int8_t>(),
      zacc.data_ptr<int64_t>(), z.data_ptr<int64_t>(), h, G, Gk, M, K, N,
      yrepsh, (unsigned long long)seed_r, (unsigned long long)seed_s, sp,
      (int)seed_offset, (int)ts_k, (unsigned long long)seed_t);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return z;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  MASKEDML_AES_ROOT_PYBIND(m);
  m.def("bmm_tc_pv_hpc_raw", &bmm_tc_pv_hpc_raw,
        "product of two masked matrices on Tensor Cores",
        py::arg("x"), py::arg("v"), py::arg("seed_r"),
        py::arg("seed_s"), py::arg("device_seeds") = py::none(),
        py::arg("seed_offset") = 0, py::arg("ts_k") = 0,
        py::arg("seed_t") = 0);
}
