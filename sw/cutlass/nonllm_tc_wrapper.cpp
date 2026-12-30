#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>

#include "aes_root.h"

#include "wgrad_tc_api.cuh"
#include "conv_tc_api.cuh"
#include "bert_tc_api.cuh"
#include "bert_main_tc_api.cuh"

void maskedml_aes_set_root(const unsigned int* rk) {
  nonllm_tc::wgrad_tc_install_aes_root(rk);
  nonllm_tc::conv_tc_install_aes_root(rk);
  nonllm_tc::maskedml_aes_set_root_bert_bmm_h64(rk);
  nonllm_tc::maskedml_aes_set_root_bert_main(rk);
}

static const int64_t* seed_ptr_opt(const c10::optional<torch::Tensor>& sd,
                                   int64_t base, int64_t n) {
  if (!sd.has_value()) return nullptr;
  TORCH_CHECK(sd->dtype() == torch::kInt64 && sd->is_cuda() && sd->is_contiguous(),
              "device_seeds must be a contiguous CUDA int64 tensor");
  TORCH_CHECK(base >= 0 && base + n <= sd->numel(),
              "device seed block is outside device_seeds");
  return sd->data_ptr<int64_t>();
}

static void chk_i64(const torch::Tensor& t, const char* who, bool contig = true) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kInt64 &&
              (!contig || t.is_contiguous()),
              who, " expects a CUDA int64 tensor");
}

// Weight gradients
torch::Tensor wgrad_tc_full(
    torch::Tensor x, torch::Tensor g,
    int64_t n, int64_t KH, int64_t KW, int64_t OH, int64_t OW,
    int64_t ph, int64_t pw, int64_t sh, int64_t sw,
    int64_t seed_r, int64_t seed_m,
    c10::optional<torch::Tensor> device_seeds = c10::nullopt,
    int64_t seed_offset = 0) {
  chk_i64(x, "wgrad_tc_full(x)", false);
  chk_i64(g, "wgrad_tc_full(g)", false);
  TORCH_CHECK(x.dim() == 4 && x.size(0) == 2 * n, "wgrad_tc_full x shape mismatch");
  TORCH_CHECK(g.dim() == 4 && g.size(0) == 2 * n, "wgrad_tc_full g shape mismatch");

  const int Cin  = static_cast<int>(x.size(1));
  const int H    = static_cast<int>(x.size(2));
  const int W    = static_cast<int>(x.size(3));
  const int Cout = static_cast<int>(g.size(1));
  const long long L = OH * OW;
  const long long K = n * L;
  const int M  = Cin * static_cast<int>(KH) * static_cast<int>(KW);
  const int M2 = 2 * M;
  const int Cout2 = 2 * Cout;

  TORCH_CHECK((Cout == 16 || (Cout >= 32 && Cout % 32 == 0)) && OW % 4 == 0 && static_cast<long long>(M) * (Cout >> 4) <= 65535,
              "wgrad_tc_full: 16 or a multiple of 32 output channels, width a multiple of 4");
  TORCH_CHECK(g.stride(1) == 1 && g.stride(3) == Cout && g.stride(2) == OW * Cout && g.stride(0) == L * Cout &&
              (reinterpret_cast<uintptr_t>(g.data_ptr<int64_t>()) & 15u) == 0, "wgrad_tc_full(g) expects channels-last");

  const int64_t* sd = seed_ptr_opt(device_seeds, seed_offset, 2);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  const int splits = nonllm_tc::wgrad_tc_choose_splits(M2, Cout2, K);
  const size_t rhs_bytes = nonllm_tc::wgrad_rhs_u8_bytes(K, Cout);

  auto opts_u8 = x.options().dtype(torch::kUInt8);
  auto rhs_u8  = torch::empty({static_cast<int64_t>(rhs_bytes)}, opts_u8);
  auto z       = torch::empty({Cout2, Cin, KH, KW}, x.options());

  nonllm_tc::wgrad_rhs_u8_launch(
      g.data_ptr<int64_t>(), static_cast<unsigned long long>(seed_r),
      rhs_u8.data_ptr<uint8_t>(), static_cast<int>(n), Cout, L,
      g.stride(0), g.stride(1), g.stride(2), g.stride(3),
      static_cast<int>(OW), sd, seed_offset, stream);

  auto products = torch::empty({splits, M2, Cout2}, x.options());

  nonllm_tc::wgrad_tc_wgmma_launch(
      x.data_ptr<int64_t>(), rhs_u8.data_ptr<uint8_t>(),
      products.data_ptr<int64_t>(),
      static_cast<int>(n), Cin, H, W,
      static_cast<int>(KH), static_cast<int>(KW),
      static_cast<int>(OH), static_cast<int>(OW),
      static_cast<int>(ph), static_cast<int>(pw),
      static_cast<int>(sh), static_cast<int>(sw),
      Cout2, splits,
      x.stride(0), x.stride(1), x.stride(2), x.stride(3), stream);

  nonllm_tc::wgrad_fin_launch(
      products.data_ptr<int64_t>(), static_cast<unsigned long long>(seed_m),
      z.data_ptr<int64_t>(), splits, M, Cout,
      0, 0, sd, seed_offset, stream);

  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return z;
}

// Convolution with masked weights
torch::Tensor conv_ss_tc(
    torch::Tensor x, torch::Tensor w,
    int64_t sh, int64_t sw, int64_t ph, int64_t pw,
    int64_t seed_r, int64_t seed_s,
    c10::optional<torch::Tensor> device_seeds,
    int64_t seed_offset,
    bool channels_last,
    bool flip_hw,
    int64_t log2_div,
    int64_t seed_ts) {
  chk_i64(x, "conv_ss_tc(x)", false);
  chk_i64(w, "conv_ss_tc(w)", false);
  TORCH_CHECK(x.dim() == 4 && (x.size(0) % 2 == 0), "conv_ss_tc x expects [2n, CI, H, W]");
  TORCH_CHECK(w.dim() == 4 && (w.size(0) % 2 == 0), "conv_ss_tc w expects [2*CO, CI, FH, FW]");
  TORCH_CHECK(x.size(1) == w.size(1), "conv_ss_tc CI mismatch");
  TORCH_CHECK(log2_div >= 1 && log2_div <= 29, "conv_ss_tc log2_div out of range");

  const int n  = static_cast<int>(x.size(0) / 2);
  const int CI = static_cast<int>(x.size(1));
  const int H  = static_cast<int>(x.size(2));
  const int W  = static_cast<int>(x.size(3));
  const int CO = static_cast<int>(w.size(0) / 2);
  const int FH = static_cast<int>(w.size(2));
  const int FW = static_cast<int>(w.size(3));

  auto desc = nonllm_tc::make_conv_desc(
      n, CI, CO, H, W, FH, FW,
      static_cast<int>(sh), static_cast<int>(sw),
      static_cast<int>(ph), static_cast<int>(pw));

  auto out = channels_last
      ? torch::empty({2 * n, CO, desc.OH, desc.OW},
                     x.options().memory_format(torch::MemoryFormat::ChannelsLast))
      : torch::empty({2 * n, CO, desc.OH, desc.OW}, x.options());

  const size_t ws_bytes = nonllm_tc::conv_ss_packed_w_bytes(CO, CI, FH, FW);
  auto w_ws = torch::empty({static_cast<int64_t>(ws_bytes)}, x.options().dtype(torch::kUInt8));

  nonllm_tc::Tensor4DView xv{x.data_ptr<int64_t>(), x.stride(0), x.stride(1), x.stride(2), x.stride(3)};
  nonllm_tc::Filter4DView wv{w.data_ptr<int64_t>(), w.stride(0), w.stride(1), w.stride(2), w.stride(3)};
  nonllm_tc::Tensor4DMutView ov{out.data_ptr<int64_t>(), out.stride(0), out.stride(1), out.stride(2), out.stride(3)};

  const int64_t* sd = seed_ptr_opt(device_seeds, seed_offset, 3);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  nonllm_tc::launch_conv_ss_tc_wgmma(
      xv, wv, ov, desc, w_ws.data_ptr<uint8_t>(),
      static_cast<uint64_t>(seed_r), static_cast<uint64_t>(seed_s),
      sd, seed_offset, stream,
      flip_hw, static_cast<int>(log2_div), static_cast<uint64_t>(seed_ts));

  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// Convolution with public weights
py::object conv_pub_prep_w(torch::Tensor w) {
  chk_i64(w, "conv_pub_prep_w(w)", false);
  TORCH_CHECK(w.dim() == 4, "conv_pub_prep_w expects [CO, CI, FH, FW]");
  const int CO = static_cast<int>(w.size(0));
  const int CI = static_cast<int>(w.size(1));
  const int FH = static_cast<int>(w.size(2));
  const int FW = static_cast<int>(w.size(3));

  const int64_t wmin = w.min().item<int64_t>();
  const int64_t wmax = w.max().item<int64_t>();
  int lvls = -1;
  if (wmin >= -32896LL && wmax <= 32639LL) {
    lvls = 2;
  } else if (wmin >= -8421504LL && wmax <= 8355711LL) {
    lvls = 3;
  } else {
    return py::none();
  }

  const size_t bytes = nonllm_tc::conv_pub_packed_w_bytes(CO, CI, FH, FW, lvls);
  auto w_packed = torch::empty({static_cast<int64_t>(bytes)}, w.options().dtype(torch::kInt8));

  nonllm_tc::Filter4DView wv{w.data_ptr<int64_t>(), w.stride(0), w.stride(1), w.stride(2), w.stride(3)};
  nonllm_tc::launch_conv_prep_w_pub_s8(
      wv, CO, CI, FH, FW, lvls,
      w_packed.data_ptr<int8_t>(), at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return py::make_tuple(w_packed, lvls);
}

torch::Tensor conv_pub_tc(
    torch::Tensor x, torch::Tensor w_packed,
    int64_t lvls,
    int64_t CO, int64_t FH, int64_t FW,
    int64_t sh, int64_t sw, int64_t ph, int64_t pw,
    int64_t log2_div, int64_t split_k,
    int64_t seed_ts,
    c10::optional<torch::Tensor> device_seeds = c10::nullopt,
    int64_t seed_offset = 0) {
  chk_i64(x, "conv_pub_tc(x)", false);
  TORCH_CHECK(w_packed.is_cuda() && w_packed.scalar_type() == torch::kInt8 && w_packed.is_contiguous(),
              "conv_pub_tc w_packed expects contiguous CUDA int8");
  TORCH_CHECK(x.dim() == 4 && (x.size(0) % 2 == 0), "conv_pub_tc x expects [2n, CI, H, W]");
  TORCH_CHECK(log2_div >= 0 && log2_div <= 29, "conv_pub_tc: log2_div 0..29");

  const int n  = static_cast<int>(x.size(0) / 2);
  const int CI = static_cast<int>(x.size(1));
  const int H  = static_cast<int>(x.size(2));
  const int W  = static_cast<int>(x.size(3));

  auto desc = nonllm_tc::make_conv_desc(
      n, CI, static_cast<int>(CO), H, W,
      static_cast<int>(FH), static_cast<int>(FW),
      static_cast<int>(sh), static_cast<int>(sw),
      static_cast<int>(ph), static_cast<int>(pw));

  int sk = static_cast<int>(split_k);
  if (log2_div > 0) {
    sk = 1;
  } else if (sk <= 0) {
    const int kt = (CI * desc.FH * desc.FW + 31) / 32;
    const int Mtot = (2 * n) * desc.OH * desc.OW;
    if (Mtot <= 128 && desc.CO >= 64) {
      sk = kt;
    } else if (Mtot <= 512 && desc.CO >= 32 && (desc.sh > 1 || desc.sw > 1)) {
      sk = kt;
    } else if (Mtot <= 512 && desc.CO >= 32 && lvls == 3) {
      sk = kt;
    } else {
      sk = 1;
    }
    if (sk < 1) sk = 1;
  }

  auto out = torch::empty({2 * n, desc.CO, desc.OH, desc.OW},
                          x.options().memory_format(torch::MemoryFormat::ChannelsLast));

  nonllm_tc::Tensor4DView xv{x.data_ptr<int64_t>(), x.stride(0), x.stride(1), x.stride(2), x.stride(3)};
  nonllm_tc::Tensor4DMutView ov{out.data_ptr<int64_t>(), out.stride(0), out.stride(1), out.stride(2), out.stride(3)};

  const int64_t* sd = (log2_div > 0) ? seed_ptr_opt(device_seeds, seed_offset, 1) : nullptr;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  nonllm_tc::launch_conv_pub_tc_wgmma(
      xv, w_packed.data_ptr<int8_t>(),
      static_cast<int>(lvls),
      ov, desc,
      static_cast<int>(log2_div), sk, static_cast<uint64_t>(seed_ts), sd, seed_offset,
      stream);

  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

bool bmm_h64_supported(int64_t h, int64_t G, int64_t M, int64_t K, int64_t N) {
  return nonllm_tc::bert_bmm_h64_supported(h, G, M, K, N);
}

std::tuple<torch::Tensor, bool> bmm_h64_tc(
    torch::Tensor xv, torch::Tensor yv,
    int64_t seed_r, int64_t seed_s,
    c10::optional<torch::Tensor> device_seeds = c10::nullopt,
    int64_t seed_offset = 0,
    int64_t fin_k = 0, int64_t fin_k2 = 0, int64_t cmul = 0,
    int64_t seed_t = 0, int64_t seed_t2 = 0) {
  chk_i64(xv, "bmm_h64_tc(xv)", false);
  chk_i64(yv, "bmm_h64_tc(yv)", false);
  TORCH_CHECK(xv.dim() == 4 && yv.dim() == 4 && (xv.size(0) % 2 == 0) && xv.size(0) == yv.size(0),
              "bmm_h64_tc expects 4D [2h, G, M, K] x [2h, Gy, K, N]");
  const int64_t h  = xv.size(0) / 2;
  const int64_t G  = xv.size(1);
  const int64_t Gy = yv.size(1);
  const int64_t M  = xv.size(2);
  const int64_t K  = xv.size(3);
  const int64_t N  = yv.size(3);
  TORCH_CHECK(yv.size(2) == K && Gy > 0 && (G % Gy == 0), "bmm_h64_tc shape mismatch");

  const int nseeds = (cmul != 0 && fin_k2 > 0) ? 4 : (fin_k > 0 ? 3 : 2);
  const int64_t* sd = seed_ptr_opt(device_seeds, seed_offset, nseeds);

  auto out = torch::empty({2 * h * G, M, N}, xv.options());

  nonllm_tc::BertBmmH64Params p{};
  p.x = xv.data_ptr<int64_t>();
  p.y = yv.data_ptr<int64_t>();
  p.out = out.data_ptr<int64_t>();
  p.h = h; p.G = G; p.M = M; p.K = K; p.N = N;
  p.xs0 = xv.stride(0); p.xsg = xv.stride(1); p.xsm = xv.stride(2); p.xsk = xv.stride(3);
  p.ys0 = yv.stride(0); p.ysg = yv.stride(1); p.ysk = yv.stride(2); p.ysn = yv.stride(3);
  p.yrep = G / Gy;
  p.seed_r = static_cast<unsigned long long>(seed_r);
  p.seed_s = static_cast<unsigned long long>(seed_s);
  p.device_seeds = sd;
  p.seed_offset = seed_offset;
  p.fin_k = static_cast<int>(fin_k);
  p.fin_k2 = static_cast<int>(fin_k2);
  p.cmul = cmul;
  p.seed_t = static_cast<unsigned long long>(seed_t);
  p.seed_t2 = static_cast<unsigned long long>(seed_t2);

  int rc = nonllm_tc::bert_bmm_h64_tc_launch(p, at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  TORCH_CHECK(rc > 0, "bmm_h64_tc: this shape is not supported");
  return std::make_tuple(out, rc == 2);
}

torch::Tensor bert_main_pack_bcat(torch::Tensor b_cat, int64_t N, int64_t K) {
  TORCH_CHECK(b_cat.is_cuda() && b_cat.scalar_type() == torch::kInt8 && b_cat.is_contiguous(),
              "bert_main_pack_bcat expects contiguous CUDA int8");
  TORCH_CHECK(b_cat.numel() == 2 * N * K, "bert_main_pack_bcat numel mismatch");
  TORCH_CHECK(N > 0 && (N % 32 == 0) && K > 0 && (K % 32 == 0), "bert_main_pack_bcat shape unsupported");
  const size_t bytes = nonllm_tc::bert_main_wpack_bytes(static_cast<int>(N), static_cast<int>(K));
  auto w_pack = torch::empty({static_cast<int64_t>(bytes)}, b_cat.options());
  nonllm_tc::bert_main_pack_bcat_launch(
      b_cat.data_ptr<int8_t>(), w_pack.data_ptr<int8_t>(),
      static_cast<int>(N), static_cast<int>(K),
      at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return w_pack;
}

py::object bert_main_prep_w_mixed(torch::Tensor w_nk) {
  chk_i64(w_nk, "bert_main_prep_w_mixed(w_nk)", false);
  TORCH_CHECK(w_nk.dim() == 2, "bert_main_prep_w_mixed expects [N, K]");
  const int N = static_cast<int>(w_nk.size(0));
  const int K = static_cast<int>(w_nk.size(1));
  TORCH_CHECK(N > 0 && (N % 32 == 0) && K > 0 && (K % 32 == 0),
              "bert_main_prep_w_mixed requires N%32==0 and K%32==0");

  auto w_c = w_nk.contiguous();
  const int64_t wmin = w_c.min().item<int64_t>();
  const int64_t wmax = w_c.max().item<int64_t>();
  if (wmin < -8421504LL || wmax > 8355711LL) {
    return py::none();
  }

  auto b0 = ((w_c + 128) & 255) - 128;
  auto r1 = (w_c - b0).bitwise_right_shift(8);
  auto b1 = ((r1 + 128) & 255) - 128;
  auto r2 = (r1 - b1).bitwise_right_shift(8);

  const int n_tiles = N / 32;
  auto tile_need = r2.reshape({n_tiles, 32 * K}).ne(0).any(1).to(torch::kCPU);
  const bool* need_ptr = tile_need.data_ptr<bool>();

  auto slot_cpu = torch::empty({n_tiles}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU));
  int32_t* slot_ptr = slot_cpu.data_ptr<int32_t>();
  int n_lv3_tiles = 0;
  for (int nt = 0; nt < n_tiles; ++nt) {
    slot_ptr[nt] = need_ptr[nt] ? (n_lv3_tiles++) : -1;
  }

  auto opts_i8 = w_c.options().dtype(torch::kInt8);
  auto w_pack_01 = torch::empty(
      {static_cast<int64_t>(nonllm_tc::bert_main_wpack_bytes(N, K))}, opts_i8);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if (n_lv3_tiles == 0) {
    nonllm_tc::bert_main_prep_w_mixed_launch(
        w_c.data_ptr<int64_t>(), w_pack_01.data_ptr<int8_t>(), nullptr, nullptr,
        N, K, w_c.stride(0), w_c.stride(1), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return py::make_tuple(w_pack_01, py::none(), py::none(), 0);
  }

  auto tile_slot_gpu = slot_cpu.to(w_c.device(), /*non_blocking=*/false);
  auto w_pack_2 = torch::empty(
      {static_cast<int64_t>(nonllm_tc::bert_main_wpack_lvl2_bytes(n_lv3_tiles, K))}, opts_i8);
  nonllm_tc::bert_main_prep_w_mixed_launch(
      w_c.data_ptr<int64_t>(), w_pack_01.data_ptr<int8_t>(),
      w_pack_2.data_ptr<int8_t>(), tile_slot_gpu.data_ptr<int32_t>(),
      N, K, w_c.stride(0), w_c.stride(1), stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return py::make_tuple(w_pack_01, w_pack_2, tile_slot_gpu, n_lv3_tiles);
}

int64_t bert_main_kouter(
    torch::Tensor x2, torch::Tensor w_pack, torch::Tensor out,
    c10::optional<torch::Tensor> bias = c10::nullopt,
    c10::optional<torch::Tensor> res = c10::nullopt,
    int64_t log2_div = 0, int64_t seed_ts = 0,
    c10::optional<torch::Tensor> device_seeds = c10::nullopt,
    int64_t seed_offset = 0, int64_t splitk = 0,
    c10::optional<torch::Tensor> w_pack_lvl2 = c10::nullopt,
    c10::optional<torch::Tensor> tile_lv2_slot = c10::nullopt) {
  chk_i64(x2, "bert_main_kouter(x2)", true);
  chk_i64(out, "bert_main_kouter(out)", true);
  TORCH_CHECK(w_pack.is_cuda() && w_pack.scalar_type() == torch::kInt8 && w_pack.is_contiguous(),
              "bert_main_kouter w_pack expects contiguous CUDA int8");
  const int M = static_cast<int>(x2.size(0));
  const int K = static_cast<int>(x2.size(1));
  const int N = static_cast<int>(out.size(1));
  TORCH_CHECK(out.size(0) == M, "bert_main_kouter out M mismatch");
  if (!nonllm_tc::bert_main_supported(M, K, N, 3)) return 0;

  const int8_t* w2_ptr = nullptr;
  const int32_t* slot_ptr = nullptr;
  if (w_pack_lvl2.has_value() && w_pack_lvl2->numel() > 0 &&
      tile_lv2_slot.has_value() && tile_lv2_slot->numel() > 0) {
    TORCH_CHECK(w_pack_lvl2->is_cuda() && w_pack_lvl2->scalar_type() == torch::kInt8 &&
                w_pack_lvl2->is_contiguous(),
                "bert_main_kouter w_pack_lvl2 expects contiguous CUDA int8");
    TORCH_CHECK(tile_lv2_slot->is_cuda() && tile_lv2_slot->scalar_type() == torch::kInt32 &&
                tile_lv2_slot->is_contiguous() && tile_lv2_slot->numel() == N / 32,
                "bert_main_kouter tile_lv2_slot expects contiguous CUDA int32 [N/32]");
    w2_ptr = w_pack_lvl2->data_ptr<int8_t>();
    slot_ptr = tile_lv2_slot->data_ptr<int32_t>();
  }

  const int64_t* bias_ptr = nullptr;
  if (bias.has_value() && bias->numel() > 0) {
    chk_i64(*bias, "bert_main_kouter(bias)", true);
    bias_ptr = bias->data_ptr<int64_t>();
  }
  const int64_t* res_ptr = nullptr;
  if (res.has_value() && res->numel() > 0) {
    chk_i64(*res, "bert_main_kouter(res)", true);
    res_ptr = res->data_ptr<int64_t>();
  }

  nonllm_tc::BertMainKouterParams p{};
  p.A = x2.data_ptr<int64_t>();
  p.W_pack = w_pack.data_ptr<int8_t>();
  p.C = out.data_ptr<int64_t>();
  p.bias = bias_ptr;
  p.res = res_ptr;
  p.M = M; p.K = K; p.N = N;
  p.log2_div = static_cast<int>(log2_div);
  p.seed_ts = static_cast<unsigned long long>(seed_ts);
  p.device_seeds = (log2_div > 0) ? seed_ptr_opt(device_seeds, seed_offset, 1) : nullptr;
  p.seed_offset = seed_offset;
  p.splitk = static_cast<int>(splitk);
  p.W_pack_lvl2 = w2_ptr;
  p.tile_lv2_slot = slot_ptr;

  int rc = nonllm_tc::bert_main_kouter_tc_launch(p, at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return static_cast<int64_t>(rc);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  MASKEDML_AES_ROOT_PYBIND(m);

  m.def("wgrad_tc_full", &wgrad_tc_full,
        "weight gradient",
        py::arg("x"), py::arg("g"), py::arg("n"),
        py::arg("KH"), py::arg("KW"), py::arg("OH"), py::arg("OW"),
        py::arg("ph"), py::arg("pw"), py::arg("sh"), py::arg("sw"),
        py::arg("seed_r"), py::arg("seed_m"),
        py::arg("device_seeds") = c10::nullopt, py::arg("seed_offset") = 0);

  m.def("conv_ss_tc", &conv_ss_tc,
        "convolution with masked weights",
        py::arg("x"), py::arg("w"),
        py::arg("sh"), py::arg("sw"), py::arg("ph"), py::arg("pw"),
        py::arg("seed_r"), py::arg("seed_s"),
        py::arg("device_seeds"), py::arg("seed_offset"),
        py::arg("channels_last"),
        py::arg("flip_hw"),
        py::arg("log2_div"),
        py::arg("seed_ts") = 0);

  m.def("conv_pub_prep_w", &conv_pub_prep_w,
        "limbs of public weights",
        py::arg("w"));

  m.def("conv_pub_tc", &conv_pub_tc,
        "convolution with public weights",
        py::arg("x"), py::arg("w_packed"), py::arg("lvls"),
        py::arg("CO"), py::arg("FH"), py::arg("FW"),
        py::arg("sh"), py::arg("sw"), py::arg("ph"), py::arg("pw"),
        py::arg("log2_div"), py::arg("split_k") = 0, py::arg("seed_ts") = 0,
        py::arg("device_seeds") = c10::nullopt, py::arg("seed_offset") = 0);

  m.def("bmm_h64_supported", &bmm_h64_supported,
        "whether bmm_h64_tc supports the shapes");

  m.def("bmm_h64_tc", &bmm_h64_tc,
        "attention product of BERT",
        py::arg("xv"), py::arg("yv"), py::arg("seed_r"), py::arg("seed_s"),
        py::arg("device_seeds") = c10::nullopt, py::arg("seed_offset") = 0,
        py::arg("fin_k") = 0, py::arg("fin_k2") = 0, py::arg("cmul") = 0,
        py::arg("seed_t") = 0, py::arg("seed_t2") = 0);

  m.def("bert_main_pack_bcat", &bert_main_pack_bcat,
        "order of the limbs of the weights for bert_main_kouter",
        py::arg("b_cat"), py::arg("N"), py::arg("K"));

  m.def("bert_main_prep_w_mixed", &bert_main_prep_w_mixed,
        "limbs of weights of which some columns need three levels",
        py::arg("w_nk"));

  m.def("bert_main_kouter", &bert_main_kouter,
        "linear layer of BERT",
        py::arg("x2"), py::arg("w_pack"), py::arg("out"),
        py::arg("bias") = c10::nullopt, py::arg("res") = c10::nullopt,
        py::arg("log2_div") = 0, py::arg("seed_ts") = 0,
        py::arg("device_seeds") = c10::nullopt, py::arg("seed_offset") = 0,
        py::arg("splitk") = 0,
        py::arg("w_pack_lvl2") = c10::nullopt,
        py::arg("tile_lv2_slot") = c10::nullopt);
}
