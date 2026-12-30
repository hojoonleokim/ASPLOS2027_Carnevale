#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <vector>
#include <tuple>
#include "aes_root.h"

void bn_bwd_cuda_launch(const int64_t* g, const int64_t* x, const int64_t* mu,
                        const int64_t* rho, const int64_t* gamma,
                        int64_t* sum_g, int64_t* stats,
                        int64_t* gw, int64_t* out,
                        long long N, long long F, long long C,
                        long long c_mul, long long c_div, long long S,
                        const unsigned long long* seeds, bool cl,
                        const int64_t* sd, long long sbase,
                        bool secret_gamma, cudaStream_t stream);

void bn_stats_cuda_launch(const int64_t* x, const int64_t* rm, const int64_t* rv,
                          int64_t* stats4,
                          int64_t* nrm, int64_t* nrv,
                          long long N, long long F, long long C,
                          long long S, long long eps_i, long long c_new,
                          long long c_old, long long c_unbias,
                          const unsigned long long* seeds, bool cl,
                          const int64_t* sd, long long sbase,
                          bool secret_stats, cudaStream_t stream);

void bn_fwd_apply_cuda_launch(const int64_t* x, const int64_t* mu,
                              const int64_t* rho, const int64_t* gamma,
                              const int64_t* beta, int64_t* out,
                              long long N, long long F, long long C,
                              unsigned long long seed, unsigned long long seed_aff,
                              long long S, bool cl,
                              const int64_t* sd, long long sbase, cudaStream_t stream);

void bn_fwd_apply_relu_wmask_cuda_launch(
    const int64_t* x, const int64_t* mu, const int64_t* rho,
    const int64_t* gamma, const int64_t* beta, const int64_t* res,
    int64_t* out, int64_t* mask,
    long long N, long long F, long long C, long long S, int preshift,
    unsigned long long seed_bn, unsigned long long seed_aff,
    unsigned long long seed_relu,
    const int64_t* sd, long long sbase, cudaStream_t stream);

void bn_bwd_relu_cuda_launch(
    const int64_t* g_upstream, const int64_t* relu_mask, int64_t* g_masked,
    const int64_t* x, const int64_t* mu, const int64_t* rho, const int64_t* gamma,
    int64_t* sum_g, int64_t* stats, int64_t* gw, int64_t* out,
    long long N, long long F, long long C,
    long long c_mul, long long c_div, long long S,
    const unsigned long long* seeds, unsigned long long seed_rmul, bool cl,
    const int64_t* sd, long long sbase_rmul, long long sbase,
    bool secret_gamma, cudaStream_t stream);

void encrypt_f32_cuda_launch(const float* x, int64_t* out,
                             long long E, float scale_f,
                             unsigned long long seed,
                             const int64_t* sd, long long sbase,
                             cudaStream_t stream);

void gap2d_ts_cuda_launch(const int64_t* x, int64_t* out,
                          long long N, long long C, long long HW,
                          int k, unsigned long long seed, bool cl,
                          const int64_t* sd, long long sbase,
                          cudaStream_t stream);

static const int64_t* bn_seed_ptr(const c10::optional<torch::Tensor>& sd,
                                  int64_t base, size_t n) {
    if (!sd.has_value()) return nullptr;
    TORCH_CHECK(sd->dtype() == torch::kInt64 && sd->is_cuda() && sd->is_contiguous(),
                "device_seeds must be a contiguous CUDA int64 tensor");
    TORCH_CHECK(base >= 0 && base + (int64_t)n <= sd->numel(),
                "device seed block is outside device_seeds");
    return sd->data_ptr<int64_t>();
}

static void check_div(int64_t C, int64_t S, int64_t d, bool cl, const char* name) {
    TORCH_CHECK(cl && C <= 512 && S >= 2 && S <= (1LL << 29) && (S & (S - 1)) == 0 &&
                    d >= 2 && d <= (1LL << 61) && (d & (d - 1)) == 0,
                name, ": expected channels last, C <= 512 and divisors that are powers of two");
}

static void check_2d(const torch::Tensor& t, long long twoN, long long cols,
                     const char* name) {
    TORCH_CHECK(t.dtype() == torch::kInt64 && t.is_cuda() && t.dim() == 2
                    && t.is_contiguous() && t.size(0) == twoN && t.size(1) == cols,
                name, ": expected contiguous int64 CUDA [", twoN, ",", cols, "]");
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
bn_bwd_fused(torch::Tensor g, torch::Tensor x, torch::Tensor mu,
             torch::Tensor rho, torch::Tensor gamma, int64_t C, int64_t S,
             int64_t c_mul, int64_t c_div, std::vector<int64_t> seeds, bool cl,
             c10::optional<torch::Tensor> device_seeds = c10::nullopt,
             int64_t seed_offset = 0) {
    long long twoN = x.size(0);
    TORCH_CHECK(twoN % 2 == 0, "bn_bwd_fused: dim0 must be even (doubled batch)");
    long long N = twoN / 2;
    long long F = x.size(1);
    TORCH_CHECK(C > 0 && F % C == 0, "bn_bwd_fused: F must be divisible by C");
    TORCH_CHECK(gamma.dtype() == torch::kInt64 && gamma.is_cuda()
                    && gamma.is_contiguous()
                    && (gamma.numel() == C || gamma.numel() == 2 * C),
                "bn_bwd_fused gamma: expected contiguous int64 CUDA [C] or [2*C]");
    bool secret_gamma = (gamma.numel() == 2 * C);
    TORCH_CHECK((int64_t)seeds.size() == (secret_gamma ? 7 : 6),
                "bn_bwd_fused: expected 6 seeds (public gamma) or 7 seeds (secret gamma)");
    check_div(C, S, c_div, cl, "bn_bwd_fused");
    check_2d(x, twoN, F, "bn_bwd_fused x");
    check_2d(g, twoN, F, "bn_bwd_fused g");
    check_2d(mu, 2, C, "bn_bwd_fused mu");
    check_2d(rho, 2, C, "bn_bwd_fused rho");
    auto opts = x.options();
    auto sum_g = torch::empty({2, C}, opts);
    auto stats = torch::empty({6, C}, opts);
    auto gw = torch::empty({2, C}, opts);
    auto out = torch::empty_like(x);
    auto stream = at::cuda::getCurrentCUDAStream();
    bn_bwd_cuda_launch(g.data_ptr<int64_t>(), x.data_ptr<int64_t>(),
                       mu.data_ptr<int64_t>(), rho.data_ptr<int64_t>(),
                       gamma.data_ptr<int64_t>(),
                       sum_g.data_ptr<int64_t>(),
                       stats.data_ptr<int64_t>(), gw.data_ptr<int64_t>(),
                       out.data_ptr<int64_t>(), N, F, C, c_mul, c_div, S,
                       reinterpret_cast<const unsigned long long*>(seeds.data()),
                       cl, bn_seed_ptr(device_seeds, seed_offset, seeds.size()),
                       (long long)seed_offset, secret_gamma, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(out, sum_g, gw);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
bn_stats_fused(torch::Tensor x, torch::Tensor rm, torch::Tensor rv, int64_t C,
               int64_t S, int64_t eps_i, int64_t c_new, int64_t c_old,
               int64_t c_unbias, std::vector<int64_t> seeds, bool cl,
               c10::optional<torch::Tensor> device_seeds = c10::nullopt,
               int64_t seed_offset = 0) {
    long long twoN = x.size(0);
    TORCH_CHECK(twoN % 2 == 0, "bn_stats_fused: dim0 must be even (doubled batch)");
    long long N = twoN / 2;
    long long F = x.size(1);
    TORCH_CHECK(C > 0 && F % C == 0, "bn_stats_fused: F must be divisible by C");
    TORCH_CHECK((int64_t)seeds.size() == 2, "bn_stats_fused: expected 2 seeds");
    check_div(C, S, N * (F / C), cl, "bn_stats_fused");
    check_2d(x, twoN, F, "bn_stats_fused x");
    TORCH_CHECK(rm.dtype() == torch::kInt64 && rm.is_cuda() && rm.is_contiguous()
                    && rv.dtype() == torch::kInt64 && rv.is_cuda() && rv.is_contiguous()
                    && ((rm.numel() == C && rv.numel() == C)
                        || (rm.numel() == 2 * C && rv.numel() == 2 * C)),
                "bn_stats_fused rm/rv: expected contiguous int64 CUDA [C] or [2,C]");
    bool secret_stats = (rm.numel() == 2 * C);
    auto opts = x.options();
    auto stats4 = torch::empty({4, C}, opts);
    auto nrm = torch::empty({2, C}, opts);
    auto nrv = torch::empty({2, C}, opts);
    auto stream = at::cuda::getCurrentCUDAStream();
    bn_stats_cuda_launch(x.data_ptr<int64_t>(), rm.data_ptr<int64_t>(),
                         rv.data_ptr<int64_t>(),
                         stats4.data_ptr<int64_t>(), nrm.data_ptr<int64_t>(),
                         nrv.data_ptr<int64_t>(), N, F, C, S, eps_i, c_new,
                         c_old, c_unbias,
                         reinterpret_cast<const unsigned long long*>(seeds.data()),
                         cl, bn_seed_ptr(device_seeds, seed_offset, seeds.size()),
                         (long long)seed_offset, secret_stats, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(stats4, nrm, nrv);
}

torch::Tensor bn_fwd_apply_fused(torch::Tensor x, torch::Tensor mu,
                                 torch::Tensor rho, torch::Tensor gamma,
                                 torch::Tensor beta, int64_t C, int64_t S,
                                 int64_t seed, bool cl,
                                 c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                                 int64_t seed_offset = 0,
                                 int64_t seed_aff = 0) {
    long long twoN = x.size(0);
    TORCH_CHECK(twoN % 2 == 0, "bn_fwd_apply_fused: dim0 must be even");
    long long N = twoN / 2;
    long long F = x.size(1);
    TORCH_CHECK(C > 0 && F % C == 0, "bn_fwd_apply_fused: F must be divisible by C");
    check_div(C, S, S, cl, "bn_fwd_apply_fused");
    check_2d(x, twoN, F, "bn_fwd_apply_fused x");
    check_2d(mu, 2, C, "bn_fwd_apply_fused mu");
    check_2d(rho, 2, C, "bn_fwd_apply_fused rho");
    TORCH_CHECK(gamma.dtype() == torch::kInt64 && gamma.is_cuda()
                    && gamma.is_contiguous()
                    && beta.dtype() == torch::kInt64 && beta.is_cuda()
                    && beta.is_contiguous()
                    && gamma.numel() == 2 * C && beta.numel() == 2 * C,
                "bn_fwd_apply_fused gamma/beta: expected contiguous int64 CUDA [2*C]");
    auto out = torch::empty_like(x);
    auto stream = at::cuda::getCurrentCUDAStream();
    bn_fwd_apply_cuda_launch(x.data_ptr<int64_t>(), mu.data_ptr<int64_t>(),
                             rho.data_ptr<int64_t>(), gamma.data_ptr<int64_t>(),
                             beta.data_ptr<int64_t>(), out.data_ptr<int64_t>(),
                             N, F, C, (unsigned long long)seed,
                             (unsigned long long)seed_aff, S, cl,
                             bn_seed_ptr(device_seeds, seed_offset, 2),
                             (long long)seed_offset, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// Normalization, residual connection, and ReLU
std::tuple<torch::Tensor, torch::Tensor> bn_fwd_apply_relu_wmask_fused(
    torch::Tensor x, torch::Tensor mu, torch::Tensor rho,
    torch::Tensor gamma, torch::Tensor beta,
    c10::optional<torch::Tensor> res,
    int64_t C, int64_t S, int64_t nbits, bool bitpack, int64_t preshift,
    int64_t seed_bn, int64_t seed_aff, int64_t seed_relu,
    bool cl, bool tree,
    c10::optional<torch::Tensor> device_seeds = c10::nullopt,
    int64_t seed_offset = 0) {
    long long twoN = x.size(0);
    TORCH_CHECK(twoN % 2 == 0, "bn_fwd_apply_relu_wmask_fused: dim0 must be even");
    long long N = twoN / 2;
    long long F = x.size(1);
    TORCH_CHECK(C > 0 && F % C == 0, "bn_fwd_apply_relu_wmask_fused: F must be divisible by C");
    check_div(C, S, S, cl, "bn_fwd_apply_relu_wmask_fused");
    TORCH_CHECK(nbits == 32 && bitpack && tree && (F / C) % 2 == 0,
                "bn_fwd_apply_relu_wmask_fused: expected two packed 32-bit lanes and the tree comparison");
    check_2d(x, twoN, F, "bn_fwd_apply_relu_wmask_fused x");
    check_2d(mu, 2, C, "bn_fwd_apply_relu_wmask_fused mu");
    check_2d(rho, 2, C, "bn_fwd_apply_relu_wmask_fused rho");
    TORCH_CHECK(gamma.dtype() == torch::kInt64 && gamma.is_cuda() && gamma.is_contiguous()
                    && beta.dtype() == torch::kInt64 && beta.is_cuda() && beta.is_contiguous()
                    && gamma.numel() == 2 * C && beta.numel() == 2 * C,
                "bn_fwd_apply_relu_wmask_fused gamma/beta: expected contiguous int64 CUDA [2*C]");
    const int64_t* res_ptr = nullptr;
    if (res.has_value()) {
        check_2d(*res, twoN, F, "bn_fwd_apply_relu_wmask_fused res");
        res_ptr = res->data_ptr<int64_t>();
    }
    auto out = torch::empty_like(x);
    auto mask = torch::empty_like(x);
    auto stream = at::cuda::getCurrentCUDAStream();
    bn_fwd_apply_relu_wmask_cuda_launch(
        x.data_ptr<int64_t>(), mu.data_ptr<int64_t>(), rho.data_ptr<int64_t>(),
        gamma.data_ptr<int64_t>(), beta.data_ptr<int64_t>(), res_ptr,
        out.data_ptr<int64_t>(), mask.data_ptr<int64_t>(),
        N, F, C, S, (int)preshift,
        (unsigned long long)seed_bn, (unsigned long long)seed_aff,
        (unsigned long long)seed_relu,
        bn_seed_ptr(device_seeds, seed_offset, 3),
        (long long)seed_offset, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(out, mask);
}

// Backward pass of ReLU and batch normalization
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> bn_bwd_relu_fused(
    torch::Tensor g_upstream, torch::Tensor relu_mask,
    torch::Tensor x, torch::Tensor mu, torch::Tensor rho, torch::Tensor gamma,
    int64_t C, int64_t S, int64_t c_mul, int64_t c_div,
    std::vector<int64_t> seeds_bn, int64_t seed_rmul, bool cl,
    c10::optional<torch::Tensor> device_seeds = c10::nullopt,
    int64_t seed_offset_rmul = 0, int64_t seed_offset_bn = 0) {
    long long twoN = x.size(0);
    TORCH_CHECK(twoN % 2 == 0, "bn_bwd_relu_fused: dim0 must be even (doubled batch)");
    long long N = twoN / 2;
    long long F = x.size(1);
    TORCH_CHECK(C > 0 && F % C == 0, "bn_bwd_relu_fused: F must be divisible by C");
    TORCH_CHECK(gamma.dtype() == torch::kInt64 && gamma.is_cuda() && gamma.is_contiguous()
                    && (gamma.numel() == C || gamma.numel() == 2 * C),
                "bn_bwd_relu_fused gamma: expected contiguous int64 CUDA [C] or [2*C]");
    bool secret_gamma = (gamma.numel() == 2 * C);
    TORCH_CHECK((int64_t)seeds_bn.size() == (secret_gamma ? 7 : 6),
                "bn_bwd_relu_fused: expected 6 seeds (public gamma) or 7 seeds (secret gamma)");
    check_div(C, S, c_div, cl, "bn_bwd_relu_fused");
    check_2d(x, twoN, F, "bn_bwd_relu_fused x");
    check_2d(g_upstream, twoN, F, "bn_bwd_relu_fused g_upstream");
    check_2d(relu_mask, twoN, F, "bn_bwd_relu_fused relu_mask");
    check_2d(mu, 2, C, "bn_bwd_relu_fused mu");
    check_2d(rho, 2, C, "bn_bwd_relu_fused rho");
    const int64_t* sd = bn_seed_ptr(device_seeds, seed_offset_rmul, 1);
    if (device_seeds.has_value()) {
        (void)bn_seed_ptr(device_seeds, seed_offset_bn, seeds_bn.size());
    }
    auto opts = x.options();
    auto sum_g = torch::empty({2, C}, opts);
    auto stats = torch::empty({6, C}, opts);
    auto gw = torch::empty({2, C}, opts);
    auto out = torch::empty_like(x);
    auto g_masked = torch::empty_like(x);
    auto stream = at::cuda::getCurrentCUDAStream();
    bn_bwd_relu_cuda_launch(
        g_upstream.data_ptr<int64_t>(), relu_mask.data_ptr<int64_t>(),
        g_masked.data_ptr<int64_t>(),
        x.data_ptr<int64_t>(), mu.data_ptr<int64_t>(),
        rho.data_ptr<int64_t>(), gamma.data_ptr<int64_t>(),
        sum_g.data_ptr<int64_t>(), stats.data_ptr<int64_t>(),
        gw.data_ptr<int64_t>(), out.data_ptr<int64_t>(),
        N, F, C, c_mul, c_div, S,
        reinterpret_cast<const unsigned long long*>(seeds_bn.data()),
        (unsigned long long)seed_rmul, cl,
        sd, (long long)seed_offset_rmul, (long long)seed_offset_bn,
        secret_gamma, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(out, sum_g, gw, g_masked);
}

torch::Tensor encrypt_f32_fused(torch::Tensor x, int64_t scale, int64_t seed,
                                c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                                int64_t seed_offset = 0) {
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat32 && x.is_contiguous()
                    && x.dim() >= 1,
                "encrypt_f32_fused: expected contiguous float32 CUDA tensor");
    std::vector<int64_t> out_shape(x.sizes().begin(), x.sizes().end());
    out_shape[0] *= 2;
    auto out = torch::empty(out_shape, x.options().dtype(torch::kInt64));
    auto stream = at::cuda::getCurrentCUDAStream();
    encrypt_f32_cuda_launch(x.data_ptr<float>(), out.data_ptr<int64_t>(),
                            (long long)x.numel(), (float)scale,
                            (unsigned long long)seed,
                            bn_seed_ptr(device_seeds, seed_offset, 1),
                            (long long)seed_offset, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor gap2d_ts_fused(torch::Tensor x, int64_t N, int64_t C, int64_t HW,
                             int64_t k, int64_t seed, bool cl,
                             c10::optional<torch::Tensor> device_seeds = c10::nullopt,
                             int64_t seed_offset = 0) {
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kInt64 && x.is_contiguous(),
                "gap2d_ts_fused: expected contiguous int64 CUDA tensor");
    TORCH_CHECK(N > 0 && C > 0 && HW > 0 && k > 0 && k <= 29,
                "gap2d_ts_fused: invalid shape or shift");
    TORCH_CHECK(x.numel() == 2 * N * C * HW,
                "gap2d_ts_fused: numel mismatch");
    auto out = torch::empty({2 * N, C, 1, 1}, x.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    gap2d_ts_cuda_launch(x.data_ptr<int64_t>(), out.data_ptr<int64_t>(),
                         (long long)N, (long long)C, (long long)HW, (int)k,
                         (unsigned long long)seed, cl,
                         bn_seed_ptr(device_seeds, seed_offset, 1),
                         (long long)seed_offset, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  MASKEDML_AES_ROOT_PYBIND(m);
    m.def("bn_bwd_fused", &bn_bwd_fused,
          "backward pass of batch normalization");
    m.def("bn_bwd_relu_fused", &bn_bwd_relu_fused,
          "backward pass of ReLU and batch normalization",
          py::arg("g_upstream"), py::arg("relu_mask"), py::arg("x"),
          py::arg("mu"), py::arg("rho"), py::arg("gamma"),
          py::arg("C"), py::arg("S"), py::arg("c_mul"), py::arg("c_div"),
          py::arg("seeds_bn"), py::arg("seed_rmul"), py::arg("cl"),
          py::arg("device_seeds") = c10::nullopt,
          py::arg("seed_offset_rmul") = 0, py::arg("seed_offset_bn") = 0);
    m.def("bn_stats_fused", &bn_stats_fused,
          "mean and variance of a batch");
    m.def("bn_fwd_apply_fused", &bn_fwd_apply_fused,
          "normalization with given mean and variance",
          py::arg("x"), py::arg("mu"), py::arg("rho"), py::arg("gamma"),
          py::arg("beta"), py::arg("C"), py::arg("S"), py::arg("seed"),
          py::arg("cl"), py::arg("device_seeds") = c10::nullopt,
          py::arg("seed_offset") = 0, py::arg("seed_aff") = 0);
    m.def("bn_fwd_apply_relu_wmask_fused", &bn_fwd_apply_relu_wmask_fused,
          "normalization, residual connection, and ReLU",
          py::arg("x"), py::arg("mu"), py::arg("rho"), py::arg("gamma"),
          py::arg("beta"), py::arg("res"), py::arg("C"), py::arg("S"),
          py::arg("nbits"), py::arg("bitpack"), py::arg("preshift"),
          py::arg("seed_bn"), py::arg("seed_aff"), py::arg("seed_relu"),
          py::arg("cl"), py::arg("tree"),
          py::arg("device_seeds") = c10::nullopt, py::arg("seed_offset") = 0);
    m.def("encrypt_f32_fused", &encrypt_f32_fused,
          "shares of a floating-point tensor",
          py::arg("x"), py::arg("scale"), py::arg("seed"),
          py::arg("device_seeds") = c10::nullopt, py::arg("seed_offset") = 0);
    m.def("gap2d_ts_fused", &gap2d_ts_fused,
          "average pooling",
          py::arg("x"), py::arg("N"), py::arg("C"), py::arg("HW"),
          py::arg("k"), py::arg("seed"), py::arg("cl"),
          py::arg("device_seeds") = c10::nullopt, py::arg("seed_offset") = 0);
}
