// Reciprocal (softmax)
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
enum { RC_INLINE = 0, RC_TAPE = 1 };
static const int RC_WORDS = 68;

template <class ST>
__device__ __forceinline__ Share recip_np2_chain(ST* st, u64 v0, u64 v1, long long KC, long long K3, long long K2, long long K1,
                                                 long long K0, int log2S, int newton, long long rnd) {
    // One-hot position of the leading one
    const Share z = ns::lead_onehot(st, v0, v1);
    u64 rev0, rev1, wr0, wr1;
    word_b2a(st, __brevll(z.s0) >> 1, __brevll(z.s1) >> 1, &rev0, &rev1);
    word_b2a(st, (u64)__brev((unsigned int)z.s0), (u64)__brev((unsigned int)z.s1), &wr0, &wr1);

    u64 t0, t1, uu0, uu1;
    pini_mul1(st, v0, v1, rev0, rev1, &t0, &t1);
    ns::ts2_nonneg_st(st, t0, t1, 47, &uu0, &uu1);

    const u64 w0 = uu0 - (u64)KC, w1 = uu1;
    u64 q0 = w0 * (u64)K3 + (u64)K2, q1 = w1 * (u64)K3;
    ts::ts1_biased_st(st, q0, q1, log2S, &q0, &q1);
    u64 p0, p1;
    pini_mul1(st, w0, w1, q0, q1, &p0, &p1);
    ts::ts1_biased_st(st, p0, p1, log2S, &p0, &p1);
    p0 += (u64)K1;
    u64 chat0, chat1;
    pini_mul1(st, w0, w1, p0, p1, &chat0, &chat1);
    ts::ts1_biased_st(st, chat0, chat1, log2S, &chat0, &chat1);
    chat0 += (u64)K0;

    constexpr bool IN_PLACE = mask_is_hwfifo<ST>::value;
    constexpr int FIN = 3;
    RegStream<FIN> fin;
    if constexpr (!IN_PLACE) {
#pragma unroll
        for (int k = 0; k < FIN; ++k) fin.w[k] = curand(st);
        fin.i = 0;
    }

    if (newton != 0) {
        u64 a0, a1, c20, c21, c2u0, c2u1;
        pini_mul1(st, chat0, chat1, chat0, chat1, &a0, &a1);
        ts::ts1_biased_st(st, a0, a1, log2S, &c20, &c21);
        pini_mul1(st, c20, c21, uu0, uu1, &a0, &a1);
        ts::ts1_biased_st(st, a0, a1, log2S, &c2u0, &c2u1);
        chat0 = 2 * chat0 - c2u0;
        chat1 = 2 * chat1 - c2u1;
    }

    u64 r0, r1;
    Share y;
    if constexpr (IN_PLACE) {
        pini_mul1(st, chat0, chat1, wr0, wr1, &r0, &r1);
        ts::ts1_nonneg_wide_st(st, r0 + (u64)rnd, r1, 16, &y.s0, &y.s1);
    } else {
        pini_mul1(&fin, chat0, chat1, wr0, wr1, &r0, &r1);
        r0 += (u64)rnd;
        ts::ts1_nonneg_wide_st(&fin, r0, r1, 16, &y.s0, &y.s1);
    }
    return y;
}

template <class RNG, int MODE, int ROWS>
__global__ void recip_np2_kernel(const int64_t* __restrict__ x, int64_t* __restrict__ out, long long N, long long F,
                                 long long KC, long long K3, long long K2, long long K1, long long K0,
                                 int log2S, int newton, long long rnd,
                                 unsigned long long s_a2b, unsigned long long s_sor, unsigned long long s_brev,
                                 unsigned long long s_bwr, unsigned long long s_sep, unsigned long long s_a47,
                                 unsigned long long s_b47, unsigned long long s_poly1, unsigned long long s_poly2,
                                 unsigned long long s_pol1, unsigned long long s_pol2, unsigned long long s_fin,
                                 unsigned long long s_a16, unsigned long long s_b16,
                                 const int64_t* __restrict__ device_seeds, long long seed_offset) {
    MaskBlock<RNG> mblk;
    if (device_seeds != nullptr) s_a2b = (u64)device_seeds[seed_offset];
    (void)s_sor; (void)s_brev; (void)s_bwr; (void)s_sep; (void)s_a47; (void)s_b47; (void)s_poly1; (void)s_poly2; (void)s_pol1;
    (void)s_pol2; (void)s_fin; (void)s_a16; (void)s_b16;
    const long long total = N * F;
    long long e;
    Share y;
    if constexpr (MODE == RC_TAPE) {
        __shared__ __align__(16) unsigned int tape[ROWS * RC_WORDS];
        const long long row0 = (long long)blockIdx.x * ROWS;
        const long long left = total - row0;
        ns::rows_fill<RNG, RC_WORDS, ROWS>(tape, mblk, s_a2b, (u64)blockIdx.x, left < ROWS ? (int)left : ROWS);
        e = row0 + threadIdx.x;
        if (threadIdx.x >= ROWS || e >= total) return;
        ns::TapeStream st = ns::tape_at<RNG>(tape, (int)threadIdx.x * RC_WORDS);
        y = recip_np2_chain(&st, (u64)x[e], (u64)x[e + total], KC, K3, K2, K1, K0, log2S, newton, rnd);
    } else {
        e = blockIdx.x * (long long)blockDim.x + threadIdx.x;
        if (e >= total) return;
        typename ns::stream_of<RNG>::type st;
        ns::open<RNG>(&st, mblk, s_a2b, (u64)e, 0u);
        y = recip_np2_chain(&st, (u64)x[e], (u64)x[e + total], KC, K3, K2, K1, K0, log2S, newton, rnd);
    }
    out[e] = (int64_t)y.s0;
    out[e + total] = (int64_t)y.s1;
}

void recip_np2_cuda_launch(const int64_t* x, int64_t* out,
                           long long N, long long F,
                           long long KC, long long K3, long long K2,
                           long long K1, long long K0,
                           int log2S, int newton, long long rnd,
                           const unsigned long long* seeds,
                           const int64_t* device_seeds, long long seed_offset,
                           cudaStream_t stream) {
    const long long total = N * F;
    if (total <= 0) return;
    const int threads = 256;
    ns::check_scale(log2S);
    const long long tape_max = 4096;
    #define RECIP_NP2_GO(RNGT, MODE, ROWS)                                                 \
        recip_np2_kernel<RNGT, MODE, ROWS><<<(unsigned int)((total + (ROWS) - 1) / (ROWS)), threads, \
                                mask_smem<RNGT>::words * sizeof(unsigned int), stream>>>(  \
            x, out, N, F, KC, K3, K2, K1, K0, log2S, newton, rnd,                          \
            seeds[0], seeds[1], seeds[2], seeds[3], seeds[4], seeds[5],                    \
            seeds[6], seeds[7], seeds[8], seeds[9], seeds[10], seeds[11],                  \
            seeds[12], seeds[13], device_seeds, seed_offset)
    MASKEDML_MASK_DISPATCH((
        [&](auto gen_) {
            typedef typename decltype(gen_)::type G_;
            if constexpr (mask_is_hwfifo<G_>::value || mask_philox_stream<G_>::value) RECIP_NP2_GO(G_, RC_INLINE, 256);
            else if (total <= tape_max) RECIP_NP2_GO(G_, RC_TAPE, 32);
            else RECIP_NP2_GO(G_, RC_TAPE, 64);
        }(ns::Gen<RNGSEL>{})));
    #undef RECIP_NP2_GO
}

MASKEDML_AES_ROOT_DEFINE
