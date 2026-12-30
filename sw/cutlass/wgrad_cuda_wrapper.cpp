#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>
#include "aes_root.h"

void wgrad_rhs_launch(const int64_t*, unsigned long long, int64_t*, int, int,
                      long long, long long, long long, long long, long long,
                      int, const int64_t*, long long, cudaStream_t);
void wgrad_fin_launch(const int64_t*, unsigned long long, int64_t*, int, long long,
                      int, int, unsigned long long, const int64_t*, long long,
                      cudaStream_t);

static const int64_t* wg_seed_ptr(const c10::optional<torch::Tensor>& sd,
                                  int64_t base, int64_t n) {
  if (!sd.has_value()) return nullptr;
  TORCH_CHECK(sd->dtype() == torch::kInt64 && sd->is_cuda() && sd->is_contiguous(),
              "device_seeds must be a contiguous CUDA int64 tensor");
  TORCH_CHECK(base >= 0 && base + n <= sd->numel(),
              "device seed block is outside device_seeds");
  return sd->data_ptr<int64_t>();
}

static void chk(const torch::Tensor& t, const char* who, bool contig = true) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kInt64 &&
              (!contig || t.is_contiguous()),
              who, " expects a CUDA int64 tensor");
}

void wgrad_mm_launch(const int64_t*, const int64_t*, int64_t*, int, int, int, int,
                     int, int, int, int, int, int, int, int, int, long long, int,
                     long long, long long, long long, long long, cudaStream_t);
void pm_rhs_launch(const int64_t*, unsigned long long, int64_t*, long long, long long,
                   long long, long long, long long, const int64_t*, long long,
                   cudaStream_t);
void pm_fin_launch(const int64_t*, unsigned long long, int64_t*, long long, long long,
                   int, unsigned long long, const int64_t*, long long,
                   cudaStream_t);

torch::Tensor wgrad_rhs(torch::Tensor g, int64_t seed_r, int64_t n,
                        c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                        int64_t seed_offset = 0) {
  chk(g, "wgrad_rhs", false);
  TORCH_CHECK(g.dim() == 4 && g.size(0) == 2 * n, "wgrad_rhs expects g [2n, Cout, OH, OW]");
  const int64_t Cout = g.size(1), L = g.size(2) * g.size(3);
  auto rhs = torch::empty({n * L, 2 * Cout}, g.options());
  wgrad_rhs_launch(g.data_ptr<int64_t>(), (unsigned long long)seed_r,
                   rhs.data_ptr<int64_t>(), (int)n, (int)Cout, L,
                   g.stride(0), g.stride(1), g.stride(2), g.stride(3),
                   (int)g.size(3), wg_seed_ptr(device_seeds, seed_offset, 1),
                   (long long)seed_offset,
                   at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return rhs;
}

torch::Tensor wgrad_fin(torch::Tensor products, int64_t seed_m, int64_t Cout,
                        int64_t Cin, int64_t KH, int64_t KW, int64_t ts_k,
                        int64_t seed,
                        c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                        int64_t seed_offset = 0) {
  chk(products, "wgrad_fin");
  TORCH_CHECK(products.dim() == 3, "wgrad_fin expects products [splits, 2M, 2Cout]");
  const int64_t splits = products.size(0), M = products.size(1) / 2;
  TORCH_CHECK(products.size(1) == 2 * M && products.size(2) == 2 * Cout &&
              M == Cin * KH * KW,
              "wgrad_fin shape mismatch");
  TORCH_CHECK(ts_k >= 0 && ts_k <= 62, "wgrad_fin ts_k out of range");
  auto z = torch::empty({2 * Cout, Cin, KH, KW}, products.options());
  wgrad_fin_launch(products.data_ptr<int64_t>(), (unsigned long long)seed_m,
                   z.data_ptr<int64_t>(), (int)splits, M, (int)Cout, (int)ts_k,
                   (unsigned long long)seed,
                   wg_seed_ptr(device_seeds, seed_offset, ts_k ? 3 : 2),
                   (long long)seed_offset,
                   at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return z;
}

torch::Tensor pm_rhs(torch::Tensor y, int64_t seed_r,
                     c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                     int64_t seed_offset = 0) {
  TORCH_CHECK(y.dim() == 3 && y.size(0) == 2 && y.is_cuda() && y.dtype() == torch::kInt64,
              "pm_rhs expects int64 CUDA y [2, K, N]");
  const int64_t K = y.size(1), N = y.size(2);
  auto rhs = torch::empty({K, 2 * N}, y.options());
  pm_rhs_launch(y.data_ptr<int64_t>(), (unsigned long long)seed_r, rhs.data_ptr<int64_t>(),
                K, N, y.stride(0), y.stride(1), y.stride(2),
                wg_seed_ptr(device_seeds, seed_offset, 1), (long long)seed_offset,
                at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return rhs;
}

torch::Tensor pm_fin(torch::Tensor P, int64_t seed_s, int64_t ts_k, int64_t seed_t,
                     c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                     int64_t seed_offset = 0) {
  chk(P, "pm_fin");
  TORCH_CHECK(P.dim() == 3 && P.size(0) == 2 && P.size(2) % 2 == 0, "pm_fin expects P [2, M, 2N]");
  TORCH_CHECK(ts_k >= 0 && ts_k <= 62, "pm_fin ts_k out of range");
  const int64_t M = P.size(1), N = P.size(2) / 2;
  auto z = torch::empty({2, M, N}, P.options());
  pm_fin_launch(P.data_ptr<int64_t>(), (unsigned long long)seed_s, z.data_ptr<int64_t>(),
                M, N, (int)ts_k, (unsigned long long)seed_t,
                wg_seed_ptr(device_seeds, seed_offset, ts_k ? 3 : 2), (long long)seed_offset,
                at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return z;
}

torch::Tensor wgrad_mm(torch::Tensor x, torch::Tensor rhs, int64_t n,
                       int64_t KH, int64_t KW, int64_t OH, int64_t OW,
                       int64_t ph, int64_t pw, int64_t sh, int64_t sw,
                       int64_t splits) {
  chk(x, "wgrad_mm", false); chk(rhs, "wgrad_mm");
  TORCH_CHECK(x.dim() == 4 && x.size(0) == 2 * n, "wgrad_mm expects x [2n, Cin, H, W]");
  const int64_t Cin = x.size(1), H = x.size(2), W = x.size(3);
  const int64_t M2 = 2 * Cin * KH * KW, Cout2 = rhs.size(1);
  const int64_t kfull = n * OH * OW;
  TORCH_CHECK(rhs.size(0) == kfull && splits > 0 && kfull % splits == 0, "wgrad_mm slice mismatch");
  auto products = torch::empty({splits, M2, Cout2}, x.options());
  wgrad_mm_launch(x.data_ptr<int64_t>(), rhs.data_ptr<int64_t>(),
                  products.data_ptr<int64_t>(), (int)n, (int)Cin, (int)H,
                  (int)W, (int)KH, (int)KW, (int)OH, (int)OW, (int)ph, (int)pw,
                  (int)sh, (int)sw, (int)Cout2, kfull / splits, (int)splits,
                  x.stride(0), x.stride(1), x.stride(2), x.stride(3),
                  at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return products;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  MASKEDML_AES_ROOT_PYBIND(m);
  m.def("wgrad_mm", &wgrad_mm, "GEMM for the weight gradient");
  m.def("pm_rhs", &pm_rhs, "right operand of the product of two masked matrices",
        py::arg("y"), py::arg("seed_r"),
        py::arg("device_seeds") = c10::nullopt, py::arg("seed_offset") = 0);
  m.def("pm_fin", &pm_fin, "sum of its parts, masked and truncated",
        py::arg("P"), py::arg("seed_s"), py::arg("ts_k"), py::arg("seed_t"),
        py::arg("device_seeds") = c10::nullopt, py::arg("seed_offset") = 0);
  m.def("wgrad_rhs", &wgrad_rhs, "gradient of the output, masked again",
        py::arg("g"), py::arg("seed_r"), py::arg("n"),
        py::arg("device_seeds") = c10::nullopt, py::arg("seed_offset") = 0);
  m.def("wgrad_fin", &wgrad_fin, "sum of the parts of the weight gradient, masked and truncated",
        py::arg("products"), py::arg("seed_m"), py::arg("Cout"), py::arg("Cin"),
        py::arg("KH"), py::arg("KW"), py::arg("ts_k"), py::arg("seed"),
        py::arg("device_seeds") = c10::nullopt, py::arg("seed_offset") = 0);
}
