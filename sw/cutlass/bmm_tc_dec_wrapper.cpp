#include "aes_root.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>
#include <tuple>

int bmm_tc_dec_launch(
    const int64_t *x, const int64_t *y, int64_t *z, unsigned long long *zacc,
    long long h, long long G, long long M, long long K, long long N,
    long long sx0, long long sxg, long long sxm, long long sxk, long long sy0,
    long long syg, long long syk, long long syn, unsigned long long seed_r,
    unsigned long long seed_s, long long yrep, const int64_t *device_seeds,
    long long seed_offset, int ts_k, int ts_k2, long long cmul,
    unsigned long long seed_t, unsigned long long seed_t2, cudaStream_t stream);

static void check_i64_cuda(const torch::Tensor &t, const char *who) {
  TORCH_CHECK(t.is_cuda() && t.dtype() == torch::kInt64, who,
              ": int64 CUDA tensor expected");
}

static int64_t gqa_rep(const torch::Tensor &x, const torch::Tensor &y,
                       const char *who) {
  TORCH_CHECK(y.dim() == 4 && y.size(0) == x.size(0), who,
              ": y [2h, Gk, K, N] expected");
  const int64_t G = x.size(1), Gk = y.size(1);
  TORCH_CHECK(Gk >= 1 && G % Gk == 0, who, ": G must be a multiple of Gk");
  TORCH_CHECK(y.size(2) == x.size(3), who, ": K mismatch");
  return G / Gk;
}

static const int64_t *seed_ptr_of(const c10::optional<torch::Tensor> &ds,
                                  int64_t off, int64_t need) {
  if (!ds.has_value())
    return nullptr;
  TORCH_CHECK(ds->dtype() == torch::kInt64 && ds->is_cuda() &&
                  ds->is_contiguous(),
              "device_seeds must be a contiguous CUDA int64 tensor");
  TORCH_CHECK(off >= 0 && off + need <= ds->numel(),
              "seed_offset outside device_seeds");
  return ds->data_ptr<int64_t>();
}

std::tuple<torch::Tensor, int64_t>
bmm_tc_dec_hpc(torch::Tensor x, torch::Tensor y, int64_t seed_r, int64_t seed_s,
               c10::optional<torch::Tensor> device_seeds = c10::nullopt,
               int64_t seed_offset = 0, int64_t ts_k = 0, int64_t ts_k2 = 0,
               int64_t cmul = 0, int64_t seed_t = 0, int64_t seed_t2 = 0) {
  check_i64_cuda(x, "bmm_tc_dec_hpc");
  check_i64_cuda(y, "bmm_tc_dec_hpc");
  TORCH_CHECK(x.dim() == 4 && x.size(0) % 2 == 0,
              "bmm_tc_dec_hpc expects x [2h, G, M, K]");
  TORCH_CHECK(ts_k >= 0 && ts_k <= 62 && ts_k2 >= 0 && ts_k2 <= 62,
              "ts_k out of range");
  const c10::cuda::CUDAGuard guard(x.device());
  const int64_t rep = gqa_rep(x, y, "bmm_tc_dec_hpc");
  long long h = x.size(0) / 2, G = x.size(1), M = x.size(2), K = x.size(3),
            N = y.size(3);
  auto z = torch::empty({2 * h * G, M, N}, x.options());
  const int64_t nseeds = 2 + (ts_k ? 1 : 0) + (ts_k2 ? 1 : 0);
  const int64_t *sp = seed_ptr_of(device_seeds, seed_offset, nseeds);
  const bool yt = (y.stride(3) != 1);
  torch::Tensor zacc;
  unsigned long long *zp = nullptr;
  if (!yt) {
    zacc = torch::empty({2 * h * G * M * N}, x.options());
    zp = reinterpret_cast<unsigned long long *>(zacc.data_ptr<int64_t>());
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  int code = bmm_tc_dec_launch(
      x.data_ptr<int64_t>(), y.data_ptr<int64_t>(), z.data_ptr<int64_t>(), zp,
      h, G, M, K, N, x.stride(0), x.stride(1), x.stride(2), x.stride(3),
      y.stride(0), y.stride(1), y.stride(2), y.stride(3),
      (unsigned long long)seed_r, (unsigned long long)seed_s, rep, sp,
      seed_offset, (int)ts_k, (int)ts_k2, cmul, (unsigned long long)seed_t,
      (unsigned long long)seed_t2, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  TORCH_CHECK(code != 0, "bmm_tc_dec_hpc: unsupported shape (M<=8, QK: "
                         "K=128/syk=1/N%32; PV: N=128/K%32)");
  return std::make_tuple(z, (int64_t)((ts_k || cmul) ? 1 : 0));
}

bool bmm_tc_dec_supported(torch::Tensor x, torch::Tensor y) {
  if (!x.is_cuda() || x.dtype() != torch::kInt64 || x.dim() != 4 ||
      x.size(0) % 2)
    return false;
  if (!y.is_cuda() || y.dtype() != torch::kInt64 || y.dim() != 4 ||
      y.size(0) != x.size(0))
    return false;
  const int64_t G = x.size(1), Gk = y.size(1);
  if (Gk < 1 || G % Gk || y.size(2) != x.size(3))
    return false;
  const int64_t h = x.size(0) / 2, M = x.size(2), K = x.size(3), N = y.size(3);
  if (M < 1 || M > 8 || h < 1 || G < 1 || h > 65535 || G > 65535)
    return false;
  if (((uintptr_t)y.data_ptr<int64_t>() & 15) != 0)
    return false;
  const int64_t syk = y.stride(2), syn = y.stride(3), sy0 = y.stride(0),
                syg = y.stride(1);
  const bool yt = (syn != 1);
  if (yt) {
    if (K != 128 || syk != 1 || N % 32)
      return false;
    if ((syn * 8) % 16 || (sy0 * 8) % 16 || (syg * 8) % 16)
      return false;
    return true;
  }
  if (N != 128 || K % 32)
    return false;
  if ((syk * 8) % 16 || (sy0 * 8) % 16 || (syg * 8) % 16)
    return false;
  return true;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  MASKEDML_AES_ROOT_PYBIND(m);
  m.def("bmm_tc_dec_supported", &bmm_tc_dec_supported,
        "whether bmm_tc_dec_hpc supports the shapes");
  m.def("bmm_tc_dec_hpc", &bmm_tc_dec_hpc,
        "attention product of one decode step", py::arg("x"), py::arg("y"),
        py::arg("seed_r"), py::arg("seed_s"),
        py::arg("device_seeds") = py::none(), py::arg("seed_offset") = 0,
        py::arg("ts_k") = 0, py::arg("ts_k2") = 0, py::arg("cmul") = 0,
        py::arg("seed_t") = 0, py::arg("seed_t2") = 0);
}
