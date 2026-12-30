// Convolutions with 64-bit integer multiplications
#include <cstdint>

#include <cuda_runtime.h>

#include "conv2d_int.h"
#include "maskedml_knobs.h"

#include "aes_root.cuh"

namespace maskedml {
using u64 = unsigned long long;

#include "trunc_ts.cuh"
using ts::ts_biased_pair;

// Random words for the truncations of a thread block, in shared memory
template <class RNG, bool TS1, int N>
struct PairTsPool {
    static constexpr bool ONE = TS1 && !mask_hw_lowered<RNG>::value;
    static constexpr int WORDS = ONE ? mask_fill_words<RNG, 1, N>::value : N * 3;
};
template <class RNG, bool TS1>
__device__ __forceinline__ void pair_ts_fill(unsigned int* s, const MaskBlock<RNG>& mblk, u64 seed, u64 chunk, int n) {
    constexpr int N = 128;
    if constexpr (PairTsPool<RNG, TS1, N>::ONE) mask_cta_fill<RNG, 1, N>(s, mblk, seed, chunk, n);
    else                                        ts::ts_cta_fill_masks<RNG, N>(s, mblk, seed, chunk, n);
}
template <class RNG, bool TS1>
__device__ __forceinline__ void pair_ts(unsigned int* s, int i, u64 x0, u64 x1, int k, u64* q0, u64* q1) {
    constexpr int N = 128;
    if constexpr (PairTsPool<RNG, TS1, N>::ONE) {
        ts::ts1_biased(s[i], x0, x1, k, q0, q1);
    } else {
        BufStreamS<3> st{&s[i * 3]};
        ts::ts_biased(&st, x0, x1, k, q0, q1);
    }
}

__device__ __forceinline__ void cp_async8z(void* sdst, const void* gsrc, bool pred) {
    unsigned s = (unsigned)__cvta_generic_to_shared(sdst);
    int n = pred ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(s), "l"(gsrc), "r"(n));
}

template <int CI, int CO, int H, int W, int ROWS, int OWT, int RN, int CIG, int COT>
__global__ void __launch_bounds__((W / OWT) * ROWS * (COT / RN))
conv3x3s1_direct_kernel(const int64_t* __restrict__ x,
                        const int64_t* __restrict__ wt,
                        int64_t* __restrict__ out) {
    static_assert(W % OWT == 0 && CO % COT == 0 && COT % RN == 0 &&
                  CI % CIG == 0 && H % ROWS == 0, "bad direct-conv config");
    constexpr int NT = (W / OWT) * ROWS * (COT / RN);
    constexpr int TCH = COT / RN;
    constexpr int SROWS = ROWS + 2;
    constexpr int COLS = W + 2;
    constexpr int COLSP = W + 3;             // odd row pitch without bank conflicts
    constexpr int COP = COT + 2;
    constexpr int AW = CIG * SROWS * COLS;
    constexpr int WW = CIG * 9 * COT;
    constexpr int ITA = (AW + NT - 1) / NT;
    constexpr int ITW = (WW + NT - 1) / NT;

    __shared__ int64_t sIn[CIG * SROWS * COLSP];
    __shared__ int64_t sW[CIG * 9 * COP];

    const int tid = threadIdx.x;
    const int tych = tid % TCH;
    const int tyr = (tid / TCH) % ROWS;
    const int tyc = tid / (TCH * ROWS);
    const int b = blockIdx.y;
    const int r0 = blockIdx.x * ROWS;
    const int co0 = blockIdx.z * COT;

    u64 acc[OWT][RN] = {};

    #pragma unroll 1
    for (int cg = 0; cg < CI / CIG; ++cg) {
        if (cg) __syncthreads();
        const int cbase = cg * CIG;
        const int64_t* xb = x + (long long)b * H * W * CI + cbase;
        #pragma unroll
        for (int e = 0; e < ITA; ++e) {
            int idx = tid + e * NT;
            if (idx < AW) {
                int c = idx % CIG;
                int wv = (idx / CIG) % COLS;
                int r = idx / (CIG * COLS);
                int h = r0 - 1 + r, ww = wv - 1;
                bool ok = (h >= 0 && h < H && ww >= 0 && ww < W);
                const int64_t* src = ok ? xb + ((long long)h * W + ww) * CI + c : xb;
                cp_async8z(&sIn[(c * SROWS + r) * COLSP + wv], src, ok);
            }
        }
        // sW[c][t][co] = weight[co0 + co][t / 3][t % 3][cbase + c]
        #pragma unroll
        for (int e = 0; e < ITW; ++e) {
            int idx = tid + e * NT;
            if (idx < WW) {
                int c = idx % CIG;
                int t = (idx / CIG) % 9;
                int co = idx / (CIG * 9);
                cp_async8z(&sW[(c * 9 + t) * COP + co],
                           wt + ((long long)(co0 + co) * 9 + t) * CI + cbase + c, true);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();

        #pragma unroll
        for (int ci = 0; ci < CIG; ++ci) {
            #pragma unroll
            for (int kh = 0; kh < 3; ++kh) {
                const u64* pA = (const u64*)sIn
                    + (ci * SROWS + tyr + kh) * COLSP + tyc * OWT;
                const u64* pW = (const u64*)sW + (ci * 9 + kh * 3) * COP + tych * RN;
                u64 wr[3][RN];
                #pragma unroll
                for (int kw = 0; kw < 3; ++kw)
                    #pragma unroll
                    for (int j = 0; j < RN; ++j)
                        wr[kw][j] = pW[kw * COP + j];
                u64 a0 = pA[0], a1 = pA[1];
                #pragma unroll
                for (int ow = 0; ow < OWT; ++ow) {
                    u64 a2 = pA[ow + 2];
                    #pragma unroll
                    for (int j = 0; j < RN; ++j)
                        acc[ow][j] += a0 * wr[0][j] + a1 * wr[1][j] + a2 * wr[2][j];
                    a0 = a1; a1 = a2;
                }
            }
        }
    }

    const long long obase =
        (((long long)b * H + r0 + tyr) * W + tyc * OWT) * CO + co0 + tych * RN;
    #pragma unroll
    for (int ow = 0; ow < OWT; ++ow)
        #pragma unroll
        for (int j = 0; j < RN; ++j) {
            out[obase + (long long)ow * CO + j] = (long long)acc[ow][j];
        }
}

template <class RNG, bool TS1>
__global__ void conv_generic_pair_kernel(const int64_t* __restrict__ x,
                                         const int64_t* __restrict__ wt,
                                         int64_t* __restrict__ out,
                                         Conv2DParams p, int log2_div,
                                         long long halfN,
                                         unsigned long long seed,
                                         const int64_t* __restrict__ seedp,
                                         int seed_idx) {
    MaskBlock<RNG> mblk;
    __shared__ unsigned int s_ts[PairTsPool<RNG, TS1, 128>::WORDS];
    const int oh = blockIdx.x;
    const long long bh = blockIdx.y;
    const long long blk_idx0 = (long long)blockIdx.z * (long long)blockDim.x;
    const long long idx = blk_idx0 + (long long)threadIdx.x;
    const long long owco = (long long)p.OW * p.CO;
    const long long rem = owco - blk_idx0;
    const int blk_n = (rem > 0) ? (int)(rem < (long long)blockDim.x ? rem : (long long)blockDim.x) : 0;
    const bool active = (idx < owco);
    int co = 0, ow = 0;
    u64 acc0 = 0, acc1 = 0;
    if (active) {
        co = (int)(idx % p.CO);
        ow = (int)(idx / p.CO);
        const u64* x0 = (const u64*)x + bh * p.H * p.W * p.CI;
        const u64* x1 = (const u64*)x + (bh + halfN) * p.H * p.W * p.CI;
        const u64* w = (const u64*)wt + (long long)co * p.FH * p.FW * p.CI;
        for (int fh = 0; fh < p.FH; ++fh) {
            const int ih = oh * p.strideH - p.zPadHLeft + fh;
            if (ih < 0 || ih >= p.H) continue;
            for (int fw = 0; fw < p.FW; ++fw) {
                const int iw = ow * p.strideW - p.zPadWLeft + fw;
                if (iw < 0 || iw >= p.W) continue;
                const u64* px0 = x0 + ((long long)ih * p.W + iw) * p.CI;
                const u64* px1 = x1 + ((long long)ih * p.W + iw) * p.CI;
                const u64* pw = w + (fh * p.FW + fw) * p.CI;
                for (int ci = 0; ci < p.CI; ++ci) {
                    const u64 f = pw[ci];
                    acc0 += px0[ci] * f;
                    acc1 += px1[ci] * f;
                }
            }
        }
    }
    const unsigned long long sd =
        seedp ? (unsigned long long)seedp[seed_idx] : seed;
    const unsigned long long chunk_id =
        ((unsigned long long)bh * (unsigned long long)gridDim.x + (unsigned long long)oh)
        * (unsigned long long)gridDim.z + (unsigned long long)blockIdx.z;
    pair_ts_fill<RNG, TS1>(s_ts, mblk, (u64)sd, chunk_id, blk_n);
    if (active) {
        const long long ohalf = halfN * p.OH * p.OW * p.CO;
        const long long e = ((bh * p.OH + oh) * p.OW + ow) * p.CO + co;
        u64 q0, q1;
        pair_ts<RNG, TS1>(s_ts, (int)threadIdx.x, acc0, acc1, log2_div, &q0, &q1);
        out[e] = (long long)q0;
        out[e + ohalf] = (long long)q1;
    }
}

static bool launch_generic_pair(Conv2DParams const& p, const int64_t* I,
                                const int64_t* F, int64_t* O, int log2_div,
                                unsigned long long seed, const int64_t* seedp,
                                int seed_idx, cudaStream_t stream) {
    if (p.N % 2 != 0 || p.N / 2 > 65535 || p.OH > 65535) return false;
    const long long halfN = p.N / 2;
    const long long owco = (long long)p.OW * p.CO;
    constexpr int NT = 128;
    dim3 grid((unsigned)p.OH, (unsigned)halfN, (unsigned)((owco + NT - 1) / NT));
    MASKEDML_MASK_DISPATCH((
        conv_generic_pair_kernel<RNGSEL, true><<<grid, NT, mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
            I, F, O, p, log2_div, halfN, seed, seedp, seed_idx)));
    return true;
}

template <int CI, int CO, int H, int W, int ROWS, int OWT, int RN, int CIG, int COT>
static bool launch_direct(Conv2DParams const& p, const int64_t* I, const int64_t* F,
                          int64_t* O, cudaStream_t stream) {
    if (p.CI != CI || p.CO != CO || p.H != H || p.W != W || p.N > 65535)
        return false;
    constexpr int NT = (W / OWT) * ROWS * (COT / RN);
    dim3 grid(H / ROWS, (unsigned)p.N, CO / COT);
    conv3x3s1_direct_kernel<CI, CO, H, W, ROWS, OWT, RN, CIG, COT>
        <<<grid, NT, 0, stream>>>(I, F, O);
    return true;
}

static bool use_h100_tiles() {
    static const bool v = [] {
        int dev = 0, major = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        return major == 9;
    }();
    return v;
}

#define CDK(CI_, CO_, H_, W_, ROWS_, OWT_, RN_, CIG_, COT_) \
    launch_direct<CI_, CO_, H_, W_, ROWS_, OWT_, RN_, CIG_, COT_>( \
        p, I, F, O, stream)

bool conv2d_direct_try(Conv2DParams const& p, const int64_t* I, const int64_t* F,
                       int64_t* O, cudaStream_t stream) {
    if (p.FH != 3 || p.FW != 3 || p.strideH != 1 || p.strideW != 1 ||
        p.zPadHLeft != 1 || p.zPadHRight != 1 ||
        p.zPadWLeft != 1 || p.zPadWRight != 1 ||
        p.OH != p.H || p.OW != p.W)
        return false;
    if (use_h100_tiles()) {
        if (p.N >= 256) {
            if (CDK(16, 16, 32, 32, 4, 8, 2, 4, 16)) return true;
        } else {
            if (CDK(16, 16, 32, 32, 4, 4, 2, 8, 8)) return true;
        }
        if (CDK(32, 32, 16, 16, 4, 4, 2, 4, 16)) return true;
        if (CDK(64, 64, 8, 8, 4, 4, 2, 4, 16)) return true;
    }
    if (CDK(16, 16, 32, 32, 4, 4, 2, 8, 8)) return true;
    if (CDK(3, 16, 32, 32, 4, 8, 2, 3, 16)) return true;
    if (CDK(32, 32, 16, 16, 4, 4, 2, 8, 16)) return true;
    if (CDK(64, 64, 8, 8, 4, 4, 2, 8, 16)) return true;
    return false;
}

#undef CDK

bool conv2d_direct_pair_try(Conv2DParams const& p, const int64_t* I,
                            const int64_t* F, int64_t* O, int log2_div,
                            unsigned long long seed, const int64_t* seedp,
                            int seed_idx, cudaStream_t stream) {
    if (log2_div < 1 || log2_div > ts::TS1_MAX_K) return false;
    return launch_generic_pair(p, I, F, O, log2_div, seed, seedp, seed_idx, stream);
}

}  // namespace maskedml

MASKEDML_AES_ROOT_DEFINE
