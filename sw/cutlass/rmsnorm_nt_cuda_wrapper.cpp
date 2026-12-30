#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <vector>
#include "aes_root.h"

void rmsnorm_nt_cuda_launch(const int64_t* x, const int64_t* w,
                            const int64_t* w_tab, int64_t* out,
                            long long N, long long R, long long H,
                            long long eps_sum, long long KC, long long K3,
                            long long K2, long long K1, long long K0,
                            int log2S,
                            const unsigned long long* seeds,
                            const int64_t* device_seeds, long long seed_offset,
                            cudaStream_t stream);

void rmsnorm_nt2_cuda_launch(
    const int64_t *xa, const int64_t *wa, const int64_t *xb, const int64_t *wb,
    const int64_t *w_tab, int64_t *outa, int64_t *outb, long long Na,
    long long Ra, long long Nb, long long Rb, long long H, long long eps_sum,
    long long KC, long long K3, long long K2, long long K1, long long K0,
    int log2S, const unsigned long long *seeds, const int64_t *device_seeds,
    long long seed_offset, cudaStream_t stream);

torch::Tensor rmsnorm_nt_fused(torch::Tensor x, torch::Tensor w, int64_t H,
                               torch::Tensor w_tab, int64_t eps_sum,
                               int64_t KC, int64_t K3, int64_t K2, int64_t K1,
                               int64_t K0, int64_t S,
                               std::vector<int64_t> seeds,
                               c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                               int64_t seed_offset = 0) {
    TORCH_CHECK(x.dtype() == torch::kInt64, "rmsnorm_nt_fused expects int64");
    TORCH_CHECK(x.is_cuda(), "rmsnorm_nt_fused expects a CUDA tensor");
    TORCH_CHECK(x.dim() == 2, "rmsnorm_nt_fused expects a 2D [2N, R*H] tensor");
    TORCH_CHECK(w.dtype() == torch::kInt64 && w.is_cuda() && w.numel() == H,
                "w must be a CUDA int64[H] tensor");
    TORCH_CHECK(w_tab.dtype() == torch::kInt64 && w_tab.is_cuda()
                && w_tab.numel() == 64, "w_tab must be a CUDA int64[64] tensor");
    TORCH_CHECK(seeds.size() == 14, "rmsnorm_nt_fused expects 14 site seeds");
    TORCH_CHECK(S > 1 && (S & (S - 1)) == 0, "S must be a power of two > 1");
    auto xc = x.contiguous();
    long long twoN = xc.size(0);
    TORCH_CHECK(twoN % 2 == 0, "dim0 must be even (stacked-party shares)");
    long long N = twoN / 2;
    long long RH = xc.size(1);
    TORCH_CHECK(H > 0 && RH % H == 0, "dim1 must be a multiple of H");
    long long R = RH / H;
    int log2S = 0;
    while ((1LL << log2S) < S) ++log2S;
    auto wc = w.contiguous();
    auto wtc = w_tab.contiguous();
    auto out = torch::empty_like(xc);
    unsigned long long hs[14];
    for (int k = 0; k < 14; ++k) hs[k] = (unsigned long long)seeds[k];
    const int64_t* seed_ptr = nullptr;
    torch::Tensor seed_buf;
    if (device_seeds.has_value()) {
        seed_buf = *device_seeds;
        TORCH_CHECK(seed_buf.dtype() == torch::kInt64 && seed_buf.is_cuda(),
                    "device_seeds must be a CUDA int64 tensor");
        TORCH_CHECK(seed_buf.is_contiguous(), "device_seeds must be contiguous");
        TORCH_CHECK(seed_buf.device() == xc.device(),
                    "device_seeds must be on the same CUDA device as x");
        TORCH_CHECK(seed_offset >= 0 && seed_offset + 14 <= seed_buf.numel(),
                    "device_seeds does not contain the 14 requested seeds");
        seed_ptr = seed_buf.data_ptr<int64_t>();
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    rmsnorm_nt_cuda_launch(xc.data_ptr<int64_t>(), wc.data_ptr<int64_t>(),
                           wtc.data_ptr<int64_t>(), out.data_ptr<int64_t>(),
                           N, R, (long long)H, (long long)eps_sum, (long long)KC,
                           (long long)K3, (long long)K2, (long long)K1,
                           (long long)K0, log2S, hs,
                           seed_ptr, (long long)seed_offset, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::tuple<torch::Tensor, torch::Tensor>
rmsnorm_nt2_fused(torch::Tensor xa, torch::Tensor wa, torch::Tensor xb,
                  torch::Tensor wb, int64_t H, torch::Tensor w_tab,
                  int64_t eps_sum, int64_t KC, int64_t K3, int64_t K2,
                  int64_t K1, int64_t K0, int64_t S, std::vector<int64_t> seeds,
                  c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                  int64_t seed_offset = 0) {
  TORCH_CHECK(xa.dtype() == torch::kInt64 && xb.dtype() == torch::kInt64,
              "rmsnorm_nt2_fused expects int64");
  TORCH_CHECK(xa.is_cuda() && xb.is_cuda(), "rmsnorm_nt2_fused expects CUDA");
  TORCH_CHECK(xa.dim() == 2 && xb.dim() == 2,
              "rmsnorm_nt2_fused expects 2D [2N, R*H] tensors");
  TORCH_CHECK(wa.dtype() == torch::kInt64 && wa.is_cuda() && wa.numel() == H,
              "wa must be a CUDA int64[H] tensor");
  TORCH_CHECK(wb.dtype() == torch::kInt64 && wb.is_cuda() && wb.numel() == H,
              "wb must be a CUDA int64[H] tensor");
  TORCH_CHECK(w_tab.dtype() == torch::kInt64 && w_tab.is_cuda() &&
                  w_tab.numel() == 64,
              "w_tab must be a CUDA int64[64] tensor");
  TORCH_CHECK(seeds.size() == 28, "rmsnorm_nt2_fused expects 28 site seeds");
  TORCH_CHECK(S > 1 && (S & (S - 1)) == 0, "S must be a power of two > 1");
  auto xac = xa.contiguous(), xbc = xb.contiguous();
  TORCH_CHECK(xac.size(0) % 2 == 0 && xbc.size(0) % 2 == 0,
              "dim0 must be even (stacked-party shares)");
  long long Na = xac.size(0) / 2, Nb = xbc.size(0) / 2;
  TORCH_CHECK(H > 0 && xac.size(1) % H == 0 && xbc.size(1) % H == 0,
              "dim1 must be a multiple of H");
  long long Ra = xac.size(1) / H, Rb = xbc.size(1) / H;
  int log2S = 0;
  while ((1LL << log2S) < S)
    ++log2S;
  auto wac = wa.contiguous(), wbc = wb.contiguous(), wtc = w_tab.contiguous();
  auto outa = torch::empty_like(xac);
  auto outb = torch::empty_like(xbc);
  unsigned long long hs[28];
  for (int k = 0; k < 28; ++k)
    hs[k] = (unsigned long long)seeds[k];
  const int64_t *seed_ptr = nullptr;
  torch::Tensor seed_buf;
  if (device_seeds.has_value()) {
    seed_buf = *device_seeds;
    TORCH_CHECK(seed_buf.dtype() == torch::kInt64 && seed_buf.is_cuda(),
                "device_seeds must be a CUDA int64 tensor");
    TORCH_CHECK(seed_buf.is_contiguous(), "device_seeds must be contiguous");
    TORCH_CHECK(seed_buf.device() == xac.device(),
                "device_seeds must be on the same CUDA device as x");
    TORCH_CHECK(seed_offset >= 0 && seed_offset + 28 <= seed_buf.numel(),
                "device_seeds does not contain the 28 requested seeds");
    seed_ptr = seed_buf.data_ptr<int64_t>();
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  rmsnorm_nt2_cuda_launch(
      xac.data_ptr<int64_t>(), wac.data_ptr<int64_t>(), xbc.data_ptr<int64_t>(),
      wbc.data_ptr<int64_t>(), wtc.data_ptr<int64_t>(),
      outa.data_ptr<int64_t>(), outb.data_ptr<int64_t>(), Na, Ra, Nb, Rb,
      (long long)H, (long long)eps_sum, (long long)KC, (long long)K3,
      (long long)K2, (long long)K1, (long long)K0, log2S, hs, seed_ptr,
      (long long)seed_offset, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return std::make_tuple(outa, outb);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    MASKEDML_AES_ROOT_PYBIND(m);
    m.def("rmsnorm_nt_fused", &rmsnorm_nt_fused,
          "RMSNorm",
          py::arg("x"), py::arg("w"), py::arg("H"), py::arg("w_tab"),
          py::arg("eps_sum"), py::arg("KC"), py::arg("K3"), py::arg("K2"),
          py::arg("K1"), py::arg("K0"), py::arg("S"), py::arg("seeds"),
          py::arg("device_seeds") = py::none(), py::arg("seed_offset") = 0);
    m.def("rmsnorm_nt2_fused", &rmsnorm_nt2_fused,
          "two RMSNorms",
          py::arg("xa"), py::arg("wa"), py::arg("xb"), py::arg("wb"),
          py::arg("H"), py::arg("w_tab"), py::arg("eps_sum"), py::arg("KC"),
          py::arg("K3"), py::arg("K2"), py::arg("K1"), py::arg("K0"),
          py::arg("S"), py::arg("seeds"), py::arg("device_seeds") = py::none(),
          py::arg("seed_offset") = 0);
}
