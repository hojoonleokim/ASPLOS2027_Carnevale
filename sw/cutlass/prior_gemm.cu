// Prior secret x secret GEMM gadgets for Table 2 (tiled CUDA-core kernel, two shares):
//   - MODE_ATHANASIOU (0): Athanasiou et al. Alg. 2 (1-SNI dot product, pre-masked output accumulators)
//   - MODE_CASSIERS   (1): Cassiers et al. Alg. 1 (per-scalar PINI multiplication inside the K loop)
#include <cuda_runtime.h>
#include <cstdint>

#include "aes_root.cuh"
#include "mask_stream.cuh"
#include "pini_core.cuh"

namespace prior_gemm {

using u64 = unsigned long long;

enum GadgetMode : int {
    MODE_ATHANASIOU = 0,
    MODE_CASSIERS = 1,
};

template <class RNG>
struct FillU64PerBlock {
    static constexpr int W = mask_block_words<RNG>::value;
    static constexpr int value = (W >= 2) ? (W / 2) : 1;
};

static __device__ __forceinline__ void mac_u64_opaque(u64& acc, u64 a, u64 b) {
    asm("mad.lo.u64 %0, %1, %2, %0;" : "+l"(acc) : "l"(a), "l"(b));
}

__device__ __forceinline__ bool qk_tile_dead(int causal, long long M, long long N,
                                             int m0, int n0, int TM, int TN,
                                             const int64_t* starts, long long bh) {
    if (causal != 3) return false;
    const long long past = N - M;
    if ((long long)n0 >= past + (long long)m0 + TM) return true;
    if (starts != nullptr) {
        const long long s = starts[bh];
        const long long diag = past + (long long)m0;
        const long long lo = (s < diag ? s : diag) & ~127LL;
        if ((long long)(n0 + TN) <= lo) return true;
    }
    return false;
}

__device__ __forceinline__ void pv_k_bounds(int causal, long long M, long long K,
                                            int m0, int TM, int TK,
                                            const int64_t* starts, long long bh,
                                            int& k_lo, int& k_end) {
    k_lo = 0;
    k_end = (int)K;
    if (causal != 2) return;
    const long long past = K - M;
    long long ke = past + (long long)m0 + TM;
    if (ke > K) ke = K;
    if (ke < TK) ke = TK;
    ke = ((ke + TK - 1) / TK) * TK;
    if (ke > K) ke = K;
    k_end = (int)ke;
    if (starts != nullptr) {
        const long long s = starts[bh];
        const long long diag = past + (long long)m0;
        const long long lo = (s < diag ? s : diag) & ~((long long)TK - 1LL);
        if (lo > 0) k_lo = (int)lo;
        if (k_lo >= k_end) k_lo = k_end - TK;
        if (k_lo < 0) k_lo = 0;
    }
}

template <int TM, int TN, int TK, int RM, int RN, int MINB,
          bool YT, int MODE, class RNG>
__global__ void __launch_bounds__((TM / RM) * (TN / RN), MINB)
prior_gemm_tiled_kernel(
        const int64_t* __restrict__ x, const int64_t* __restrict__ y,
        int64_t* __restrict__ z,
        long long h, long long G, long long M, long long K, long long N,
        long long sx0, long long sxg, long long sxm, long long sxk,
        long long sy0, long long syg, long long syk, long long syn,
        u64 seed_r, u64 seed_s, int yrep,
        int causal, const int64_t* __restrict__ starts) {
    MaskBlock<RNG> mblk;
    constexpr int TX = TN / RN, TY = TM / RM, NT = TX * TY;
    constexpr int KP = TK + 2, NP = TN + 2;
    constexpr int AE = TM * TK, BE = TK * TN;
    constexpr int W2 = FillU64PerBlock<RNG>::value;
    static_assert(TM % RM == 0 && TN % RN == 0, "bad register tile");
    static_assert(AE % NT == 0 && BE % NT == 0, "tile not thread-divisible");
    static_assert(TK % W2 == 0, "TK must be divisible by W2");
    static_assert((TM * TN) % W2 == 0 && BE % W2 == 0, "tile blocks divisible by W2");

    const int tid = threadIdx.x;
    const int tx = tid % TX, ty = tid / TX;
    const long long tilesN = N / TN;
    const int m0 = (int)(blockIdx.x / tilesN) * TM;
    const int n0 = (int)(blockIdx.x % tilesN) * TN;
    const long long g = blockIdx.y, bh = blockIdx.z;
    const long long i = bh * G + g;
    const long long Bb = h * G;
    int64_t* z0p = z + i * M * N;
    int64_t* z1p = z + (Bb + i) * M * N;

    if (qk_tile_dead(causal, M, N, m0, n0, TM, TN, starts, bh)) {
#pragma unroll
        for (int i2 = 0; i2 < RM; ++i2) {
            const long long row = (long long)(m0 + ty + i2 * TY) * N + n0;
#pragma unroll
            for (int j = 0; j < RN; ++j) {
                const int nn = tx + j * TX;
                z0p[row + nn] = 0;
                z1p[row + nn] = 0;
            }
        }
        return;
    }

    __shared__ union {
        struct {
            int64_t sA[2][TM][KP];
            int64_t sB[2][TK][NP];
        } ab;
        u64 sS[TM][TN];
    } smem;

    u64 acc0[RM][RN], acc1[RM][RN];

    if constexpr (MODE == MODE_ATHANASIOU) {
        constexpr int TOTAL_OUT = TM * TN;
        constexpr int NBLK_S = TOTAL_OUT / W2;
        const u64 tile_base = (u64)(((i * (M / TM) + (m0 / TM)) * (N / TN) + (n0 / TN)) * NBLK_S);
        for (int b = tid; b < NBLK_S; b += NT) {
            RNG st;
            mask_init(&st, mblk, seed_s, tile_base + (u64)b, 0);
            const int flat0 = b * W2;
#pragma unroll
            for (int u = 0; u < W2; ++u) {
                const int flat = flat0 + u;
                smem.sS[flat / TN][flat % TN] = maskedml::pini::random_u64(&st);
            }
        }
        __syncthreads();
#pragma unroll
        for (int i2 = 0; i2 < RM; ++i2) {
            const int mm = ty + i2 * TY;
#pragma unroll
            for (int j = 0; j < RN; ++j) {
                const int nn = tx + j * TX;
                const u64 r = smem.sS[mm][nn];
                acc0[i2][j] = 0ULL - r;
                acc1[i2][j] = r;
            }
        }
        __syncthreads();
    } else {
#pragma unroll
        for (int i2 = 0; i2 < RM; ++i2) {
#pragma unroll
            for (int j = 0; j < RN; ++j) {
                acc0[i2][j] = 0ULL;
                acc1[i2][j] = 0ULL;
            }
        }
    }

    const int64_t* xb0 = x + bh * sx0 + g * sxg;
    const int64_t* xb1 = xb0 + h * sx0;
    const int64_t* yb0 = y + bh * sy0 + (g / yrep) * syg;
    const int64_t* yb1 = yb0 + h * sy0;

    int k_lo = 0, k_end = (int)K;
    pv_k_bounds(causal, M, K, m0, TM, TK, starts, bh, k_lo, k_end);

    for (int k0 = k_lo; k0 < k_end; k0 += TK) {
        if (k0 != k_lo) __syncthreads();

#pragma unroll
        for (int e = 0; e < AE / NT; ++e) {
            const int idx = tid + e * NT;
            const int kk = idx % TK, mm = idx / TK;
            const long long xo = (long long)(m0 + mm) * sxm + (long long)(k0 + kk) * sxk;
            smem.ab.sA[0][mm][kk] = xb0[xo];
            smem.ab.sA[1][mm][kk] = xb1[xo];
        }
#pragma unroll
        for (int e = 0; e < BE / NT; ++e) {
            const int idx = tid + e * NT;
            const int kk = YT ? (idx % TK) : (idx / TN);
            const int nn = YT ? (idx / TK) : (idx % TN);
            const long long yo = (long long)(k0 + kk) * syk + (long long)(n0 + nn) * syn;
            smem.ab.sB[0][kk][nn] = yb0[yo];
            smem.ab.sB[1][kk][nn] = yb1[yo];
        }
        __syncthreads();

        if constexpr (MODE == MODE_ATHANASIOU) {
#pragma unroll 4
            for (int kk = 0; kk < TK; ++kk) {
                u64 va[RM], ve[RM], vb[RN], vd[RN];
#pragma unroll
                for (int i2 = 0; i2 < RM; ++i2) {
                    const int mm = ty + i2 * TY;
                    va[i2] = (u64)smem.ab.sA[0][mm][kk];
                    ve[i2] = (u64)smem.ab.sA[1][mm][kk];
                }
#pragma unroll
                for (int j = 0; j < RN; ++j) {
                    const int nn = tx + j * TX;
                    vb[j] = (u64)smem.ab.sB[0][kk][nn];
                    vd[j] = (u64)smem.ab.sB[1][kk][nn];
                }
#pragma unroll
                for (int i2 = 0; i2 < RM; ++i2)
#pragma unroll
                    for (int j = 0; j < RN; ++j)
                        mac_u64_opaque(acc0[i2][j], va[i2], vd[j]);
#pragma unroll
                for (int i2 = 0; i2 < RM; ++i2)
#pragma unroll
                    for (int j = 0; j < RN; ++j)
                        mac_u64_opaque(acc0[i2][j], ve[i2], vb[j]);
#pragma unroll
                for (int i2 = 0; i2 < RM; ++i2)
#pragma unroll
                    for (int j = 0; j < RN; ++j)
                        mac_u64_opaque(acc1[i2][j], va[i2], vb[j]);
#pragma unroll
                for (int i2 = 0; i2 < RM; ++i2)
#pragma unroll
                    for (int j = 0; j < RN; ++j)
                        mac_u64_opaque(acc1[i2][j], ve[i2], vd[j]);
            }
        } else {
            // Cassiers et al. Alg. 1: per-scalar PINI multiplication, consuming full PRNG blocks.
#pragma unroll 1
            for (int kg = 0; kg < TK; kg += W2) {
#pragma unroll
                for (int i2 = 0; i2 < RM; ++i2) {
                    const int mm = ty + i2 * TY;
                    const long long mg = m0 + mm;
#pragma unroll
                    for (int j = 0; j < RN; ++j) {
                        const int nn = tx + j * TX;
                        const long long ng = n0 + nn;
                        const u64 elem_k0 = (((u64)(i * M + mg) * (u64)N + (u64)ng) * (u64)K) + (u64)(k0 + kg);
                        const u64 blk = elem_k0 / (u64)W2;
                        RNG st;
                        mask_init(&st, mblk, seed_r, blk, 0);
#pragma unroll
                        for (int u = 0; u < W2; ++u) {
                            u64 o0, o1;
                            maskedml::pini::pini_mul1(
                                &st,
                                (u64)smem.ab.sA[0][mm][kg + u],
                                (u64)smem.ab.sA[1][mm][kg + u],
                                (u64)smem.ab.sB[0][kg + u][nn],
                                (u64)smem.ab.sB[1][kg + u][nn],
                                &o0, &o1);
                            acc0[i2][j] += o0;
                            acc1[i2][j] += o1;
                        }
                    }
                }
            }
        }
    }

    const long long past = N - M;
    const long long s_lo = (starts != nullptr) ? starts[bh] : 0LL;
#pragma unroll
    for (int i2 = 0; i2 < RM; ++i2) {
        const long long mg = m0 + ty + i2 * TY;
        const long long row = mg * N + n0;
#pragma unroll
        for (int j = 0; j < RN; ++j) {
            const int nn = tx + j * TX;
            const long long ng = n0 + nn;
            u64 v0 = acc0[i2][j];
            u64 v1 = acc1[i2][j];
            if (causal == 3 && (ng > past + mg || (starts != nullptr && ng < s_lo))) {
                v0 = 0ULL;
                v1 = 0ULL;
            }
            z0p[row + nn] = (int64_t)v0;
            z1p[row + nn] = (int64_t)v1;
        }
    }
}

template <int MODE, class RNG>
static void dispatch_tiled_rng(
        bool yt,
        const int64_t* x, const int64_t* y, int64_t* z,
        long long h, long long G, long long M, long long K, long long N,
        long long sx0, long long sxg, long long sxm, long long sxk,
        long long sy0, long long syg, long long syk, long long syn,
        u64 seed_r, u64 seed_s, int yrep,
        int causal, const int64_t* starts, cudaStream_t stream) {
    const size_t smem_b = mask_smem<RNG>::words * sizeof(unsigned int);
    dim3 grid((unsigned)((M / 64) * (N / 32)), (unsigned)G, (unsigned)h);
    if (yt) {
        prior_gemm_tiled_kernel<64, 32, 16, 4, 2, 2, true, MODE, RNG>
            <<<grid, 256, smem_b, stream>>>(
                x, y, z, h, G, M, K, N,
                sx0, sxg, sxm, sxk, sy0, syg, syk, syn,
                seed_r, seed_s, yrep, causal, starts);
    } else {
        prior_gemm_tiled_kernel<64, 32, 16, 4, 2, 2, false, MODE, RNG>
            <<<grid, 256, smem_b, stream>>>(
                x, y, z, h, G, M, K, N,
                sx0, sxg, sxm, sxk, sy0, syg, syk, syn,
                seed_r, seed_s, yrep, causal, starts);
    }
}

}  // namespace prior_gemm

void prior_gemm_launch(
        int mode, bool yt,
        const int64_t* x, const int64_t* y, int64_t* z,
        long long h, long long G, long long M, long long K, long long N,
        long long sx0, long long sxg, long long sxm, long long sxk,
        long long sy0, long long syg, long long syk, long long syn,
        unsigned long long seed_r, unsigned long long seed_s, int yrep,
        int causal, const int64_t* starts, cudaStream_t stream) {
    if (mode == prior_gemm::MODE_ATHANASIOU) {
        MASKEDML_MASK_DISPATCH((prior_gemm::dispatch_tiled_rng<prior_gemm::MODE_ATHANASIOU, RNGSEL>(
            yt, x, y, z, h, G, M, K, N, sx0, sxg, sxm, sxk, sy0, syg, syk, syn,
            seed_r, seed_s, yrep, causal, starts, stream)));
    } else {
        MASKEDML_MASK_DISPATCH((prior_gemm::dispatch_tiled_rng<prior_gemm::MODE_CASSIERS, RNGSEL>(
            yt, x, y, z, h, G, M, K, N, sx0, sxg, sxm, sxk, sy0, syg, syk, syn,
            seed_r, seed_s, yrep, causal, starts, stream)));
    }
}

MASKEDML_AES_ROOT_DEFINE
