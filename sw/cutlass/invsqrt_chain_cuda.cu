// Inverse square root
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdint>
#include "trunc_ts.cuh"
#include "pini_binary.cuh"
#include "aes_root.cuh"
#include "mask_stream.cuh"
#include "norm_short.cuh"

using namespace maskedml::pini;
namespace ns = norm_short;
enum { IC_INLINE = 0, IC_TAPE = 1 };
static const int IC_WORDS = 62;

template <class RNG, int MODE, int ROWS>
__global__ void invsqrt_chain_kernel(const int64_t* __restrict__ x, u64 pre, int64_t* __restrict__ out,
                                     const int64_t* __restrict__ w_tab, long long N, long long F, long long eps_sum,
                                     long long KC, long long K3, long long K2, long long K1, long long K0, int log2S,
                                     unsigned long long s_a2b, unsigned long long s_sor, unsigned long long s_brev,
                                     unsigned long long s_bce, unsigned long long s_sep, unsigned long long s_a48,
                                     unsigned long long s_b48, unsigned long long s_poly1, unsigned long long s_poly2,
                                     unsigned long long s_fin, unsigned long long s_a16, unsigned long long s_b16,
                                     const int64_t* __restrict__ device_seeds, long long seed_offset) {
    MaskBlock<RNG> mblk;
    if (device_seeds != nullptr) s_a2b = (u64)device_seeds[seed_offset];
    (void)s_sor; (void)s_brev; (void)s_bce; (void)s_sep; (void)s_a48; (void)s_b48; (void)s_poly1; (void)s_poly2; (void)s_fin;
    (void)s_a16; (void)s_b16;
    const ns::InvsqrtK kc{KC, K3, K2, K1, K0, log2S};
    const long long total = N * F;
    long long e;
    Share y;
    if constexpr (MODE == IC_TAPE) {
        __shared__ __align__(16) unsigned int tape[ROWS * IC_WORDS];
        const long long row0 = (long long)blockIdx.x * ROWS;
        const long long left = total - row0;
        ns::rows_fill<RNG, IC_WORDS, ROWS>(tape, mblk, s_a2b, (u64)blockIdx.x, left < ROWS ? (int)left : ROWS);
        e = row0 + threadIdx.x;
        if (threadIdx.x >= ROWS || e >= total) return;
        ns::TapeStream st = ns::tape_at<RNG>(tape, (int)threadIdx.x * IC_WORDS);
        y = ns::invsqrt_scalar(&st, (u64)x[e] * pre, (u64)x[e + total] * pre, w_tab, (u64)eps_sum, kc);
    } else {
        e = blockIdx.x * (long long)blockDim.x + threadIdx.x;
        if (e >= total) return;
        typename ns::stream_of<RNG>::type st;
        ns::open<RNG>(&st, mblk, s_a2b, (u64)e, 0u);
        y = ns::invsqrt_scalar(&st, (u64)x[e] * pre, (u64)x[e + total] * pre, w_tab, (u64)eps_sum, kc);
    }
    out[e] = (int64_t)y.s0;
    out[e + total] = (int64_t)y.s1;
}

void invsqrt_chain_cuda_launch(const int64_t* x, unsigned long long pre, int64_t* out,
                               const int64_t* w_tab,
                               long long N, long long F,
                               long long eps_sum,
                               long long KC, long long K3, long long K2,
                               long long K1, long long K0,
                               int log2S,
                               const unsigned long long* seeds,
                               const int64_t* device_seeds, long long seed_offset,
                               cudaStream_t stream) {
    const long long total = N * F;
    if (total <= 0) return;
    const int threads = 256;
    ns::check_scale(log2S);
    #define INVSQRT_CHAIN_GO(RNGT, MODE, ROWS)                                             \
        invsqrt_chain_kernel<RNGT, MODE, ROWS><<<(unsigned int)((total + (ROWS) - 1) / (ROWS)), threads, \
                                mask_smem<RNGT>::words * sizeof(unsigned int), stream>>>(  \
            x, pre, out, w_tab, N, F, eps_sum, KC, K3, K2, K1, K0, log2S,                  \
            seeds[0], seeds[1], seeds[2], seeds[3], seeds[4], seeds[5],                    \
            seeds[6], seeds[7], seeds[8], seeds[9], seeds[10], seeds[11],                  \
            device_seeds, seed_offset)
    MASKEDML_MASK_DISPATCH((
        [&](auto gen_) {
            typedef typename decltype(gen_)::type G_;
            if constexpr (mask_is_hwfifo<G_>::value || mask_philox_stream<G_>::value) INVSQRT_CHAIN_GO(G_, IC_INLINE, 256);
            else INVSQRT_CHAIN_GO(G_, IC_TAPE, 32);
        }(ns::Gen<RNGSEL>{})));
    #undef INVSQRT_CHAIN_GO
}

MASKEDML_AES_ROOT_DEFINE
