#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_runtime.h>
#include <cstdint>
#include "aes_root.h"

void bmm_tc_wgmma_packed_qk3_set_root(const unsigned int* rk);
void bmm_tc_wgmma_packed_general_set_root(const unsigned int* rk);

void maskedml_aes_set_root(const unsigned int* rk) {
  bmm_tc_wgmma_packed_qk3_set_root(rk);
  bmm_tc_wgmma_packed_general_set_root(rk);
}

bool bmm_tc_wgmma_packed_qk_hpc_raw_pipeline(
    const int64_t*, const int64_t*, int8_t*, int64_t*,
    long long, long long, long long, long long, long long, long long, int,
    unsigned long long, unsigned long long, const int64_t*, int,
    const int64_t*, const int64_t*);
bool bmm_tc_wgmma_packed_general_qk_pipeline(
    const int64_t*, const int64_t*, int64_t*, int8_t*, int8_t*, int64_t*,
    long long, long long, long long, long long, long long, long long, int,
    unsigned long long, unsigned long long, const int64_t*, int, int,
    const int64_t*);
bool bmm_tc_wgmma_packed_general_pv_pipeline(
    const int64_t*, const int64_t*, int64_t*, int64_t*, int8_t*, int8_t*,
    int64_t*, long long, long long, long long, long long, long long, long long,
    int, unsigned long long, unsigned long long, const int64_t*, int, int,
    const int64_t*);

namespace {
void check_hopper(const torch::Tensor& t, const char* who) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kInt64, who,
              " expects a CUDA int64 tensor");
  const cudaDeviceProp* prop = at::cuda::getDeviceProperties(t.get_device());
  TORCH_CHECK(prop != nullptr && prop->major == 9 && prop->minor == 0, who,
              " is an sm_90a/Hopper-only kernel");
}

const int64_t* seed_ptr(const c10::optional<torch::Tensor>& seeds,
                        const torch::Tensor& ref, int64_t offset) {
  if (!seeds.has_value()) return nullptr;
  const auto& s = *seeds;
  TORCH_CHECK(s.is_cuda() && s.scalar_type() == torch::kInt64 &&
                  s.is_contiguous(),
              "device_seeds must be a contiguous CUDA int64 tensor");
  TORCH_CHECK(s.device() == ref.device(),
              "device_seeds must be on the operand device");
  TORCH_CHECK(offset >= 0 && offset + 2 <= s.numel(),
              "device_seeds does not contain the requested two-seed block");
  return s.data_ptr<int64_t>();
}

const int64_t* public_ptr(const c10::optional<torch::Tensor>& value,
                          const torch::Tensor& ref, int64_t expected,
                          const char* name) {
  if (!value.has_value()) return nullptr;
  const auto& t = *value;
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kInt64 &&
                  t.is_contiguous(),
              name, " must be a contiguous CUDA int64 tensor");
  TORCH_CHECK(t.device() == ref.device(), name,
              " must be on the operand device");
  TORCH_CHECK(t.numel() == expected, name, " has the wrong element count");
  return t.data_ptr<int64_t>();
}

int gqa_rep(long long G, long long Gk, const char* who) {
  TORCH_CHECK(Gk > 0 && G % Gk == 0, who,
              " requires q-heads to be a multiple of kv-heads");
  return (int)(G / Gk);
}

}  // namespace

torch::Tensor bmm_tc_wgmma_qk_hpc_raw(
    torch::Tensor x, torch::Tensor y_nm, int64_t seed_r, int64_t seed_s,
    c10::optional<torch::Tensor> device_seeds = c10::nullopt,
    int64_t seed_offset = 0, int64_t causal = 0,
    c10::optional<torch::Tensor> starts = c10::nullopt,
    c10::optional<torch::Tensor> sent = c10::nullopt) {
  check_hopper(x, "bmm_tc_wgmma_qk_hpc_raw");
  check_hopper(y_nm, "bmm_tc_wgmma_qk_hpc_raw");
  TORCH_CHECK(x.device() == y_nm.device(), "operands must share a CUDA device");
  TORCH_CHECK(x.dim() == 4 && x.size(0) % 2 == 0 && x.is_contiguous(),
              "expects contiguous x [2h,G,M,K]");
  TORCH_CHECK(y_nm.dim() == 4 && y_nm.size(0) == x.size(0) &&
                  y_nm.is_contiguous(),
              "expects contiguous y [2h,Gk,N,K]");
  const long long h = x.size(0) / 2, G = x.size(1), M = x.size(2), K = x.size(3);
  const long long Gk = y_nm.size(1), N = y_nm.size(2);
  TORCH_CHECK(y_nm.size(3) == K, "K mismatch");
  TORCH_CHECK(N % 128 == 0 && K % 128 == 0 && K <= 8192,
              "requires N%128=K%128=0 and K <= 8192");
  TORCH_CHECK(causal == 0 || causal == 3,
              "QK causal must be 0 or 3");
  TORCH_CHECK(causal != 3 || sent.has_value(),
              "QK causal=3 requires one public sentinel");
  TORCH_CHECK(causal == 0 ? (M % 128 == 0 && !starts.has_value() && !sent.has_value())
                          : (M % 128 == 0 && N >= M),
              "requires M%128==0 (and N>=M with causal=3)");
  const int rep = gqa_rep(G, Gk, "bmm_tc_wgmma_qk_hpc_raw");
  const long long entries = h * G, groups = h * Gk;
  auto opts = x.options();
  auto dBL = torch::empty({2 * groups * N, 8 * K}, opts.dtype(torch::kInt8));
  auto z = torch::empty({2 * entries, M, N}, opts);
  const int64_t* sp = seed_ptr(device_seeds, x, seed_offset);
  const int64_t* stp = public_ptr(starts, x, entries, "starts");
  const int64_t* snp = public_ptr(sent, x, 1, "sentinel");
  bool ok = false;
  if (causal == 3) {
    ok = bmm_tc_wgmma_packed_qk_hpc_raw_pipeline(
        x.data_ptr<int64_t>(), y_nm.data_ptr<int64_t>(),
        dBL.data_ptr<int8_t>(), z.data_ptr<int64_t>(),
        h, G, Gk, M, K, N, rep, (unsigned long long)seed_r,
        (unsigned long long)seed_s, sp, (int)seed_offset, stp, snp);
  } else {
    auto dcc = torch::empty({2 * groups * N}, opts);
    auto dAL = torch::empty({2 * entries * M, 8 * K}, opts.dtype(torch::kInt8));
    ok = bmm_tc_wgmma_packed_general_qk_pipeline(
        x.data_ptr<int64_t>(), y_nm.data_ptr<int64_t>(), dcc.data_ptr<int64_t>(),
        dAL.data_ptr<int8_t>(), dBL.data_ptr<int8_t>(), z.data_ptr<int64_t>(),
        h, G, Gk, M, K, N, rep, (unsigned long long)seed_r,
        (unsigned long long)seed_s, sp, (int)seed_offset, 0, nullptr);
  }
  TORCH_CHECK(ok, "bmm_tc_wgmma_qk_hpc_raw: this shape is not supported");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return z;
}

torch::Tensor bmm_tc_wgmma_pv_hpc_raw(
    torch::Tensor x, torch::Tensor v, int64_t seed_r, int64_t seed_s,
    c10::optional<torch::Tensor> device_seeds = c10::nullopt,
    int64_t seed_offset = 0, int64_t causal = 0,
    c10::optional<torch::Tensor> starts = c10::nullopt) {
  check_hopper(x, "bmm_tc_wgmma_pv_hpc_raw");
  check_hopper(v, "bmm_tc_wgmma_pv_hpc_raw");
  TORCH_CHECK(x.device() == v.device(), "operands must share a CUDA device");
  TORCH_CHECK(x.dim() == 4 && x.size(0) % 2 == 0 && x.is_contiguous(),
              "expects contiguous x [2h,G,M,K]");
  TORCH_CHECK(v.dim() == 4 && v.size(0) == x.size(0) && v.is_contiguous(),
              "expects contiguous v [2h,Gk,K,N]");
  const long long h = x.size(0) / 2, G = x.size(1), M = x.size(2), K = x.size(3);
  const long long Gk = v.size(1), N = v.size(3);
  TORCH_CHECK(v.size(2) == K, "K mismatch");
  TORCH_CHECK(M % 128 == 0 && N == 128 && K % 128 == 0 && K <= 8192,
              "requires M%128=0, N=128, K%128=0 and K <= 8192");
  TORCH_CHECK(causal == 0 || causal == 2, "PV causal must be 0 or 2");
  TORCH_CHECK(causal == 0 || K >= M, "causal PV requires K >= M");
  TORCH_CHECK(causal != 0 || !starts.has_value(),
              "starts require a causal PV launch");
  const int rep = gqa_rep(G, Gk, "bmm_tc_wgmma_pv_hpc_raw");
  const long long entries = h * G, groups = h * Gk;
  auto opts = x.options();
  auto dV = torch::empty({x.size(0), Gk, N, K}, opts);
  const long long cc_rows = (causal == 2) ? groups * (K / 128 + 1) * N : groups * N;
  auto dcc = torch::empty({2 * cc_rows}, opts);
  auto dAL = torch::empty({2 * entries * M, 8 * K}, opts.dtype(torch::kInt8));
  auto dBL = torch::empty({2 * groups * N, 8 * K}, opts.dtype(torch::kInt8));
  auto z = torch::empty({2 * entries, M, N}, opts);
  const int64_t* sp = seed_ptr(device_seeds, x, seed_offset);
  const int64_t* stp = public_ptr(starts, x, entries, "starts");
  const bool ok = bmm_tc_wgmma_packed_general_pv_pipeline(
      x.data_ptr<int64_t>(), v.data_ptr<int64_t>(), dV.data_ptr<int64_t>(),
      dcc.data_ptr<int64_t>(), dAL.data_ptr<int8_t>(), dBL.data_ptr<int8_t>(),
      z.data_ptr<int64_t>(), h, G, Gk, M, K, N, rep,
      (unsigned long long)seed_r, (unsigned long long)seed_s, sp,
      (int)seed_offset, (int)causal, stp);
  TORCH_CHECK(ok, "bmm_tc_wgmma_pv_hpc_raw: this shape is not supported");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return z;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  MASKEDML_AES_ROOT_PYBIND(m);
  m.def("bmm_tc_wgmma_qk_hpc_raw", &bmm_tc_wgmma_qk_hpc_raw,
        "general or causal QK^T packed WGMMA",
        py::arg("x"), py::arg("y_nm"), py::arg("seed_r"),
        py::arg("seed_s"), py::arg("device_seeds") = py::none(),
        py::arg("seed_offset") = 0, py::arg("causal") = 0,
        py::arg("starts") = py::none(), py::arg("sent") = py::none());
  m.def("bmm_tc_wgmma_pv_hpc_raw", &bmm_tc_wgmma_pv_hpc_raw,
        "general or causal PV packed WGMMA",
        py::arg("x"), py::arg("v"), py::arg("seed_r"),
        py::arg("seed_s"), py::arg("device_seeds") = py::none(),
        py::arg("seed_offset") = 0, py::arg("causal") = 0,
        py::arg("starts") = py::none());
}
