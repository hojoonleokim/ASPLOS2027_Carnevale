// Product of two masked matrices with 64-bit integer multiplications
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdint>
#include "trunc_ts.cuh"
#include "aes_root.cuh"
#include "mask_stream.cuh"

typedef unsigned long long u64;

template <class RNG>
__device__ __forceinline__ u64 bmmd_philox64(const MaskBlock<RNG>& mblk,
                  unsigned long long seed, unsigned long long e) {
    RNG st;
    mask_init(&st, mblk, seed, e, 0);
    u64 hi = (u64)curand(&st);
    u64 lo = (u64)curand(&st);
    return (hi << 32) | lo;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1100
#define BMMD_MAC(acc, xv, yv) ((acc) += (xv) * (yv))
#else
static __device__ __forceinline__ u64 bmmd_opaque_add(u64 a, u64 b) {
    u64 r;
    asm volatile("add.u64 %0, %1, %2;" : "=l"(r) : "l"(a), "l"(b));
    return r;
}
#define BMMD_MAC(acc, xv, yv) ((acc) = bmmd_opaque_add((acc), (xv) * (yv)))
#endif

template <int WORDS>
__device__ __forceinline__ unsigned int* bmmd_ts_pool() {
    __shared__ unsigned int sT[WORDS];
    return sT;
}

// Truncation of the outputs of a thread, and a second one after a public factor
template <class RNG, int TM, int TN, int RM, int RN, int NT, bool SHORT, bool POOL>
__device__ __forceinline__ void bmmd_ts_short(MaskBlock<RNG> const& mblk, u64 s1, u64 s2, u64 out0, int tid, int ts_k, int ts_k2,
                                              long long cmul, u64 (&acc0)[RM][RN], u64 (&acc1)[RM][RN]) {
    if constexpr (SHORT) {
        #pragma unroll 1
        for (int w = 0; w < 2; ++w) {
            const int kt = w ? (cmul ? ts_k2 : 0) : ts_k;
            if (w && cmul) {
                #pragma unroll
                for (int i2 = 0; i2 < RM; ++i2)
                    #pragma unroll
                    for (int j = 0; j < RN; ++j) { acc0[i2][j] *= (u64)cmul; acc1[i2][j] *= (u64)cmul; }
            }
            if (!kt) continue;
            if constexpr (POOL) {
                const unsigned int* sT = bmmd_ts_pool<2 * TM * TN>();
                #pragma unroll
                for (int i2 = 0; i2 < RM; ++i2)
                    #pragma unroll
                    for (int j = 0; j < RN; ++j)
                        ts::ts1_biased(sT[w * TM * TN + (tid + (i2 * RN + j) * NT)], acc0[i2][j], acc1[i2][j], kt,
                                       &acc0[i2][j], &acc1[i2][j]);
            } else {
                RNG st;
                mask_init(&st, mblk, w ? s2 : s1, out0, 0);
                #pragma unroll
                for (int i2 = 0; i2 < RM; ++i2)
                    #pragma unroll
                    for (int j = 0; j < RN; ++j)
                        ts::ts1_biased_st(&st, acc0[i2][j], acc1[i2][j], kt, &acc0[i2][j], &acc1[i2][j]);
            }
        }
    }
}

template <class RNG>
__device__ __forceinline__ u64 bmmd_next64(RNG* st) {
    const u64 hi = (u64)curand(st);
    const u64 lo = (u64)curand(st);
    return (hi << 32) | lo;
}

template <class RNG> struct bmmd_four {
    static const bool value = mask_block_words<RNG>::value == 4 && !mask_is_hwfifo<RNG>::value;
};
// Only for the RTX 5090
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define BMMD_DEC4
#endif

template <class RNG, bool YT, int TK, int TN, int NP>
__device__ __forceinline__ void bmmd_refresh_four(const MaskBlock<RNG>& mblk, u64 seed, u64 first, int tid,
                                                  const int64_t* yb0, const int64_t* yb1, long long yo0,
                                                  long long syk, long long syn, int64_t (&sB)[2][TK][NP]) {
    #pragma unroll 4
    for (int b = 0; b < (YT ? TN : TK) / 2; ++b) {
        RNG st;
        mask_init_block(&st, mblk, seed, first, (unsigned)b);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int kk = YT ? tid : 2 * b + j, nn = YT ? 2 * b + j : tid;
            const long long yo = yo0 + (long long)kk * syk + (long long)nn * syn;
            const u64 y0 = (u64)(int64_t)yb0[yo];
            const u64 y1 = (u64)(int64_t)yb1[yo];
            const u64 r = bmmd_next64(&st);
            sB[0][kk][nn] = (int64_t)(y0 + r);
            sB[1][kk][nn] = (int64_t)(y1 - r);
        }
    }
}

// Random blocks B0 to B1 - 1 of a thread
template <class RNG, int B0, int B1, int W>
__device__ __forceinline__ void bmmd_out_words(const MaskBlock<RNG>& mblk, u64 seed, u64 index, unsigned int (&w)[W]) {
    #pragma unroll
    for (int b = B0; b < B1; ++b) {
        RNG st;
        mask_init_block(&st, mblk, seed, index, (unsigned)b);
        #pragma unroll
        for (int j = 0; j < 4; ++j) w[4 * b + j] = curand(&st);
    }
}

namespace {
struct BmmdArgs {
    const int64_t *x, *y;
    int64_t* z;
    long long h, G, M, K, N;
    long long sx0, sxg, sxm, sxk;
    long long sy0, syg, syk, syn;
    unsigned long long seed_b, seed_rc;
    int yrep;
    const int64_t* device_seeds;
    long long seed_offset;
    int ts_k, ts_k2;
    long long cmul;
    unsigned long long seed_t, seed_t2;
};
}  // namespace

template <int TM, int TN, int TK, int RM, int RN, int MINB, bool YT, bool LEAN,
          bool COFF = false, bool PRG2 = false, bool HPC = false,
          class RNG = maskedml_aes::AesStream>
__global__ void __launch_bounds__((TM / RM) * (TN / RN), MINB)
bmm_direct_kernel(const int64_t* __restrict__ x, const int64_t* __restrict__ y,
                  const int64_t* __restrict__ a, const int64_t* __restrict__ ra,
                  const int64_t* __restrict__ b, const int64_t* __restrict__ rb,
                  const int64_t* __restrict__ rc, int64_t* __restrict__ z,
                  long long h, long long G,
                  long long M, long long K, long long N,
                  long long sx0, long long sxg, long long sxm, long long sxk,
                  long long sy0, long long syg, long long syk, long long syn,
                  unsigned long long seed_a, unsigned long long seed_b,
                  unsigned long long seed_rc, int yrep,
                  const int64_t* __restrict__ device_seeds,
                  long long seed_offset, int ts_k, int ts_k2, long long cmul,
                  unsigned long long seed_t, unsigned long long seed_t2) {
    MaskBlock<RNG> mblk;
    if (device_seeds != nullptr) {
        seed_b = (u64)device_seeds[seed_offset];
        seed_rc = (u64)device_seeds[seed_offset + 1];
    }
    constexpr int TX = TN / RN, TY = TM / RM, NT = TX * TY;
    constexpr int KP = TK + 2, NP = TN + 2;   // pitches: conflict-free, 16B-aligned rows
    constexpr int AE = TM * TK, BE = TK * TN;
    static_assert(TM % RM == 0 && TN % RN == 0, "bad register tile");
    static_assert(AE % NT == 0 && BE % NT == 0, "tile not thread-divisible");
    constexpr bool SHORT = (BE / NT) < 8;
#ifdef BMMD_DEC4
    constexpr bool DEC4 = (BE / NT) >= 8 && bmmd_four<RNG>::value;
    static_assert(!DEC4 || (NT == TK && NT == 32 && RN == 1 && TM == RM), "the four-word walk is written for the decode tiles");
#else
    constexpr bool DEC4 = false;
#endif
    constexpr bool WIDE = SHORT && mask_block_words<RNG>::value == 16;      // 16-word blocks: groups of 8 values
    constexpr bool POOL = WIDE && (RM * RN) % 16 != 0;                      // truncation words drawn by the thread block
    static_assert(!WIDE || BE / 8 <= NT, "one group of r per thread at most");
    static_assert(!POOL || (TM * TN) % 16 == 0, "the pool takes whole blocks");

    __shared__ int64_t sA[2][TM][KP];
    __shared__ int64_t sB[2][TK][NP];

    const int tid = threadIdx.x;
    const int tx = tid % TX, ty = tid / TX;
    const long long tilesN = N / TN;
    const int m0 = (int)(blockIdx.x / tilesN) * TM;
    const int n0 = (int)(blockIdx.x % tilesN) * TN;
    const long long g = blockIdx.y, bh = blockIdx.z;
    const long long i = bh * G + g;

    const int64_t* xb0 = x + bh * sx0 + g * sxg;
    const int64_t* xb1 = xb0 + h * sx0;
    const int64_t* yb0 = y + bh * sy0 + (g / yrep) * syg;
    const int64_t* yb1 = yb0 + h * sy0;

    u64 acc0[RM][RN], acc1[RM][RN];
#ifdef BMMD_DEC4
    constexpr int DSB = (RM + 1) / 2;
    unsigned int dw[DEC4 ? 4 * RM + 4 : 1];
#endif
    const u64 out0 = (u64)((i * M + m0 + ty) * N + n0 + tx);      // this thread's first output element
    if constexpr (SHORT) {
        if constexpr (POOL) {
            unsigned int* sT = bmmd_ts_pool<2 * TM * TN>();
            constexpr int NBLK = TM * TN / 16;
            const u64 tile = (u64)i * (u64)((M / TM) * tilesN) + (u64)blockIdx.x;
            const u64 sd1 = device_seeds && ts_k ? (u64)device_seeds[seed_offset + 2] : seed_t;
            const u64 sd2 = device_seeds && ts_k2 ? (u64)device_seeds[seed_offset + 3] : seed_t2;
            #pragma unroll 1
            for (int w = 0; w < 2; ++w) {
                if (!(w ? (cmul && ts_k2) : ts_k)) continue;
                #pragma unroll 1
                for (int b = NT - 1 - tid; b < NBLK; b += NT) {
                    RNG st;
                    mask_init(&st, mblk, w ? sd2 : sd1, tile * (u64)NBLK + (u64)b, 0);
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) sT[w * TM * TN + b * 16 + j] = curand(&st);
                }
            }
        }
        RNG st;
        mask_init(&st, mblk, seed_rc, out0, 0);
        #pragma unroll
        for (int i2 = 0; i2 < RM; ++i2)
            #pragma unroll
            for (int j = 0; j < RN; ++j) {
                const u64 r = bmmd_next64(&st);
                acc0[i2][j] = r;
                acc1[i2][j] = 0ULL - r;
            }
#ifdef BMMD_DEC4
    } else if constexpr (DEC4) {
        bmmd_out_words<RNG, 0, DSB>(mblk, seed_rc, out0, dw);
        #pragma unroll
        for (int i2 = 0; i2 < RM; ++i2) {
            const u64 r = ((u64)dw[2 * i2] << 32) | (u64)dw[2 * i2 + 1];
            acc0[i2][0] = r;
            acc1[i2][0] = 0ULL - r;
        }
#endif
    } else {
    #pragma unroll
    for (int i2 = 0; i2 < RM; ++i2)
        #pragma unroll
        for (int j = 0; j < RN; ++j) {
            const long long mg = m0 + ty + i2 * TY, ng = n0 + tx + j * TX;
            const u64 r = bmmd_philox64<RNG>(mblk, seed_rc, (u64)((i * M + mg) * N + ng));
            acc0[i2][j] = r;
            acc1[i2][j] = 0ULL - r;
        }
    }

    for (int k0 = 0; k0 < (int)K; k0 += TK) {
        if (k0) __syncthreads();
        #pragma unroll
        for (int e = 0; e < AE / NT; ++e) {
            const int idx = tid + e * NT;
            const int kk = idx % TK, mm = idx / TK;
            const long long xo = (long long)(m0 + mm) * sxm + (long long)(k0 + kk) * sxk;
            const u64 x0 = (u64)xb0[xo], x1 = (u64)xb1[xo];
            sA[0][mm][kk] = (int64_t)x0;
            sA[1][mm][kk] = (int64_t)x1;
        }
        if constexpr (SHORT) {
            if constexpr (WIDE) {
                constexpr int FAST = YT ? TK : TN;
                if (tid < BE / 8) {
                    const int f = tid % FAST, q = 8 * (tid / FAST);
                    RNG st;
                    mask_init(&st, mblk, seed_b,
                              (u64)((i * K + (k0 + (YT ? f : q))) * N + (n0 + (YT ? q : f))), 0);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int kk = YT ? f : q + j, nn = YT ? q + j : f;
                        const long long yo = (long long)(k0 + kk) * syk + (long long)(n0 + nn) * syn;
                        const u64 y0 = (u64)(int64_t)yb0[yo];
                        const u64 y1 = (u64)(int64_t)yb1[yo];
                        const u64 r = bmmd_next64(&st);
                        sB[0][kk][nn] = (int64_t)(y0 + r);
                        sB[1][kk][nn] = (int64_t)(y1 - r);
                    }
                }
            } else {
                RNG st;
                #pragma unroll
                for (int e = 0; e < BE / NT; ++e) {
                    const int idx = tid + e * NT;
                    const int kk = YT ? idx % TK : idx / TN, nn = YT ? idx / TK : idx % TN;
                    const long long yo = (long long)(k0 + kk) * syk + (long long)(n0 + nn) * syn;
                    const u64 y0 = (u64)(int64_t)yb0[yo];
                    const u64 y1 = (u64)(int64_t)yb1[yo];
                    if (e == 0) mask_init(&st, mblk, seed_b, (u64)((i * K + (k0 + kk)) * N + (n0 + nn)), 0);
                    const u64 r = bmmd_next64(&st);
                    sB[0][kk][nn] = (int64_t)(y0 + r);
                    sB[1][kk][nn] = (int64_t)(y1 - r);
                }
            }
        } else if (YT) {
#ifdef BMMD_DEC4
          if constexpr (DEC4) {
            bmmd_refresh_four<RNG, true, TK, TN>(mblk, seed_b,
                (u64)(m0 / TM) * (u64)(h * G * K * N) + (u64)((i * K + (k0 + tid)) * N + n0), tid, yb0, yb1,
                (long long)k0 * syk + (long long)n0 * syn, syk, syn, sB);
          } else
#endif
          {
            static_assert(NT == TK, "the grain walk needs kk = tid");
            typedef mask_group_t<RNG, 8> SB;
            const MaskBlock<SB> bblk = mask_group_blk<SB, RNG>::get(mblk);
            const int kk = tid;
            const unsigned long long eb =
                (unsigned long long)((i * K + (k0 + kk)) * N + n0);
            static_assert((BE / NT) % 8 == 0, "the grain walk takes whole groups");
            for (int g = 0; g < BE / NT; g += 8) {
                SB stb;
                mask_init_aligned(&stb, bblk, seed_b, eb + (unsigned long long)g);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int nn = g + j;
                    const long long yo = (long long)(k0 + kk) * syk + (long long)(n0 + nn) * syn;
                    const u64 y0 = (u64)(int64_t)yb0[yo];
                    const u64 y1 = (u64)(int64_t)yb1[yo];
                    if (j) mask_next_index(&stb, bblk, seed_b, eb + (unsigned long long)nn);
                    const u64 bhi = (u64)curand(&stb);
                    const u64 blo = (u64)curand(&stb);
                    const u64 bv = (bhi << 32) | blo;
                    sB[0][kk][nn] = (int64_t)(y0 + bv);
                    sB[1][kk][nn] = (int64_t)(y1 - bv);
                }
            }
          }
        } else {
#ifdef BMMD_DEC4
          if constexpr (DEC4) {
            bmmd_refresh_four<RNG, false, TK, TN>(mblk, seed_b,
                (u64)(m0 / TM) * (u64)(h * G * K * N) + (u64)((i * K + k0) * N + (n0 + tid)), tid, yb0, yb1,
                (long long)k0 * syk + (long long)n0 * syn, syk, syn, sB);
          } else
#endif
          if constexpr (mask_group_gain<RNG, 8>::value) {
            static_assert(NT == TK && NT == TN, "the grain walk needs kk = tid, nn = e");
            typedef mask_group_t<RNG, 8> SB;
            const MaskBlock<SB> bblk = mask_group_blk<SB, RNG>::get(mblk);
            const int kk = tid;
            const unsigned long long eb =
                (unsigned long long)((i * K + (k0 + kk)) * N + n0);
            static_assert((BE / NT) % 8 == 0, "the grain walk takes whole groups");
            for (int g = 0; g < BE / NT; g += 8) {
                SB stb;
                mask_init_aligned(&stb, bblk, seed_b, eb + (unsigned long long)g);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int nn = g + j;
                    const long long yo = (long long)(k0 + kk) * syk + (long long)(n0 + nn) * syn;
                    const u64 y0 = (u64)(int64_t)yb0[yo];
                    const u64 y1 = (u64)(int64_t)yb1[yo];
                    if (j) mask_next_index(&stb, bblk, seed_b, eb + (unsigned long long)nn);
                    const u64 bhi = (u64)curand(&stb);
                    const u64 blo = (u64)curand(&stb);
                    const u64 bv = (bhi << 32) | blo;
                    sB[0][kk][nn] = (int64_t)(y0 + bv);
                    sB[1][kk][nn] = (int64_t)(y1 - bv);
                }
            }
          } else {
            #pragma unroll 8
            for (int e = 0; e < BE / NT; ++e) {
                const int idx = tid + e * NT;
                const int nn = idx % TN, kk = idx / TN;
                const long long yo = (long long)(k0 + kk) * syk + (long long)(n0 + nn) * syn;
                const u64 y0 = (u64)(int64_t)yb0[yo];
                const u64 y1 = (u64)(int64_t)yb1[yo];
                const u64 bv = bmmd_philox64<RNG>(mblk,
                    seed_b, (u64)((i * K + (k0 + kk)) * N + (n0 + nn)));
                sB[0][kk][nn] = (int64_t)(y0 + bv);
                sB[1][kk][nn] = (int64_t)(y1 - bv);
            }
          }
        }
        __syncthreads();

        #pragma unroll 4
        for (int kk = 0; kk < TK; ++kk) {
            u64 va[RM], ve[RM];
            #pragma unroll
            for (int i2 = 0; i2 < RM; ++i2) {
                const int mm = ty + i2 * TY;
                va[i2] = (u64)sA[0][mm][kk];
                ve[i2] = (u64)sA[1][mm][kk];
            }
            u64 vb[RN], vd[RN];
            #pragma unroll
            for (int j = 0; j < RN; ++j) {
                const int nn = tx + j * TX;
                vb[j] = (u64)sB[0][kk][nn];
                vd[j] = (u64)sB[1][kk][nn];
            }
            #pragma unroll
            for (int i2 = 0; i2 < RM; ++i2)
                #pragma unroll
                for (int j = 0; j < RN; ++j)
                    BMMD_MAC(acc0[i2][j], va[i2], vb[j]);
            #pragma unroll
            for (int i2 = 0; i2 < RM; ++i2)
                #pragma unroll
                for (int j = 0; j < RN; ++j)
                    BMMD_MAC(acc1[i2][j], va[i2], vd[j]);
            #pragma unroll
            for (int i2 = 0; i2 < RM; ++i2)
                #pragma unroll
                for (int j = 0; j < RN; ++j)
                    BMMD_MAC(acc1[i2][j], ve[i2], vb[j]);
            #pragma unroll
            for (int i2 = 0; i2 < RM; ++i2)
                #pragma unroll
                for (int j = 0; j < RN; ++j)
                    BMMD_MAC(acc1[i2][j], ve[i2], vd[j]);
        }
    }

    const long long Bb = h * G;
    int64_t* z0p = z + i * M * N;
    int64_t* z1p = z + (Bb + i) * M * N;
    const u64 s1 = device_seeds ? (u64)device_seeds[seed_offset + 2] : seed_t;
    const u64 s2 = device_seeds ? (u64)device_seeds[seed_offset + 3] : seed_t2;
    bmmd_ts_short<RNG, TM, TN, RM, RN, NT, SHORT, POOL>(mblk, s1, s2, out0, tid, ts_k, ts_k2, cmul, acc0, acc1);
#ifdef BMMD_DEC4
    if constexpr (DEC4) {
        constexpr int DT1 = (3 * RM + 3) / 4;
        const bool two = cmul && ts_k2;
        if (ts_k || two) bmmd_out_words<RNG, DSB, (DT1 > DSB ? DT1 : DSB)>(mblk, seed_rc, out0, dw);
        if (two) bmmd_out_words<RNG, (DT1 > DSB ? DT1 : DSB), RM>(mblk, seed_rc, out0, dw);
        #pragma unroll
        for (int i2 = 0; i2 < RM; ++i2) {
            if (ts_k) ts::ts1_biased(dw[2 * RM + i2], acc0[i2][0], acc1[i2][0], ts_k, &acc0[i2][0], &acc1[i2][0]);
            if (cmul) {
                acc0[i2][0] *= (u64)cmul; acc1[i2][0] *= (u64)cmul;
                if (ts_k2) ts::ts1_biased(dw[3 * RM + i2], acc0[i2][0], acc1[i2][0], ts_k2, &acc0[i2][0], &acc1[i2][0]);
            }
        }
    }
#endif
    #pragma unroll
    for (int i2 = 0; i2 < RM; ++i2) {
        const long long row = (long long)(m0 + ty + i2 * TY) * N + n0;
        #pragma unroll
        for (int j = 0; j < RN; ++j) {
            const int nn = tx + j * TX;
            u64 v0 = acc0[i2][j];
            u64 v1 = acc1[i2][j];
            if (!SHORT && !DEC4) {
                const long long e = i * M * N + row + nn;
                if (ts_k) {
                    long long q0, q1;
                    ts::ts_biased_pair<RNG>(mblk, s1, (u64)e, v0, v1, ts_k, &q0, &q1);
                    v0 = (u64)q0; v1 = (u64)q1;
                }
                if (cmul) {
                    v0 *= (u64)cmul; v1 *= (u64)cmul;
                    if (ts_k2) {
                        long long q0, q1;
                        ts::ts_biased_pair<RNG>(mblk, s2, (u64)e, v0, v1, ts_k2, &q0, &q1);
                        v0 = (u64)q0; v1 = (u64)q1;
                    }
                }
            }
            z0p[row + nn] = (int64_t)v0;
            z1p[row + nn] = (int64_t)v1;
        }
    }
}

template <class RNG>
__global__ void bmmd_hpc_splitk_init_kernel(u64* __restrict__ zacc, long long n,
                                            unsigned long long seed_s,
                                            const int64_t* __restrict__ device_seeds,
                                            long long seed_offset) {
    MaskBlock<RNG> mblk;
    if (device_seeds != nullptr)
        seed_s = (u64)device_seeds[seed_offset + 1];
    const long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (e >= n) return;
    const u64 s = bmmd_philox64<RNG>(mblk, seed_s, (u64)e);
    zacc[e] = s;
    zacc[n + e] = 0ULL - s;
}

// Write both masked matrices
template <class RNG>
__global__ void bmmd_hpc_splitk_fin_kernel(const u64* zacc,
                                           int64_t* z,
                                           long long n, int ts_k, int ts_k2,
                                           long long cmul, u64 seed_t,
                                           u64 seed_t2,
                                           const int64_t* __restrict__ dseeds,
                                           long long doff) {
    MaskBlock<RNG> mblk;
    const long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (e >= n) return;
    u64 v0 = zacc[e], v1 = zacc[n + e];
    if (ts_k) {
        const u64 s1 = dseeds ? (u64)dseeds[doff] : seed_t;
        long long q0, q1;
        ts::ts_biased_pair<RNG>(mblk, s1, (u64)e, v0, v1, ts_k, &q0, &q1);
        v0 = (u64)q0; v1 = (u64)q1;
    }
    if (cmul) {
        v0 *= (u64)cmul; v1 *= (u64)cmul;
        if (ts_k2) {
            const u64 s2 = dseeds ? (u64)dseeds[doff + 1] : seed_t2;
            long long q0, q1;
            ts::ts_biased_pair<RNG>(mblk, s2, (u64)e, v0, v1, ts_k2, &q0, &q1);
            v0 = (u64)q0; v1 = (u64)q1;
        }
    }
    z[e] = (int64_t)v0;
    z[n + e] = (int64_t)v1;
}

template <int TM, int TN, int TK, int RM, int RN, int MINB, bool PRG2 = false,
          bool HPC = false, class RNG = maskedml_aes::AesStream>
__global__ void __launch_bounds__((TM / RM) * (TN / RN), MINB)
bmm_direct_splitk_kernel(const int64_t* __restrict__ x,
                         const int64_t* __restrict__ y, u64* __restrict__ zacc,
                         long long h, long long G,
                         long long M, long long K, long long N,
                         long long sx0, long long sxg, long long sxm,
                         long long sxk,
                         long long sy0, long long syg, long long syk,
                         long long syn,
                         unsigned long long seed_a, unsigned long long seed_b,
                         unsigned long long seed_rc,
                         int yrep, int splitk,
                         const int64_t* __restrict__ device_seeds,
                         long long seed_offset) {
    MaskBlock<RNG> mblk;
    if (device_seeds != nullptr) {
        seed_b = (u64)device_seeds[seed_offset];
        seed_rc = (u64)device_seeds[seed_offset + 1];
    }
    constexpr int TX = TN / RN, TY = TM / RM, NT = TX * TY;
    constexpr int KP = TK + 2, NP = TN + 2;
    constexpr int AE = TM * TK, BE = TK * TN;
#ifdef BMMD_DEC4
    constexpr bool DEC4 = (BE / NT) >= 8 && bmmd_four<RNG>::value;
    static_assert(!DEC4 || (NT == 32 && TM == RM), "the four-word walk is written for the decode tiles");
#endif
    __shared__ int64_t sA[2][TM][KP];
    __shared__ int64_t sB[2][TK][NP];

    const int tid = threadIdx.x;
    const int tx = tid % TX, ty = tid / TX;
    const long long tilesN = N / TN;
    const int m0 = (int)(blockIdx.x / tilesN) * TM;
    const int n0 = (int)(blockIdx.x % tilesN) * TN;
    const long long g = blockIdx.y;
    const long long bh = blockIdx.z % (unsigned)h;
    const long long slice = blockIdx.z / (unsigned)h;
    const long long i = bh * G + g;

    const long long kt = K / TK;
    const long long per = (kt + splitk - 1) / splitk;
    const long long t0 = slice * per;
    const long long t1 = (t0 + per < kt) ? (t0 + per) : kt;
    if (t0 >= t1) return;   // empty slice: no draw, no atomic, no contribution

    const int64_t* xb0 = x + bh * sx0 + g * sxg;
    const int64_t* xb1 = xb0 + h * sx0;
    const int64_t* yb0 = y + bh * sy0 + (g / yrep) * syg;
    const int64_t* yb1 = yb0 + h * sy0;

    const long long Bb = h * G;
    u64 acc0[RM][RN], rsv[RM][RN], acc00[RM][RN];
#ifdef BMMD_DEC4
    if constexpr (DEC4) {
        constexpr int DSB = (RM + 1) / 2;
        unsigned int dw[4 * DSB];
        bmmd_out_words<RNG, 0, DSB>(mblk, seed_rc, (u64)((slice + 1) * Bb * M * N + (i * M + m0) * N + n0 + tid), dw);
        #pragma unroll
        for (int i2 = 0; i2 < RM; ++i2) {
            rsv[i2][0] = ((u64)dw[2 * i2] << 32) | (u64)dw[2 * i2 + 1];
            acc0[i2][0] = rsv[i2][0];
            acc00[i2][0] = 0ULL;
        }
    } else
#endif
    #pragma unroll
    for (int i2 = 0; i2 < RM; ++i2)
        #pragma unroll
        for (int j = 0; j < RN; ++j) {
            const long long mg = m0 + ty + i2 * TY, ng = n0 + tx + j * TX;
            rsv[i2][j] = bmmd_philox64<RNG>(mblk,
                seed_rc,
                (u64)((slice + 1) * Bb * M * N + (i * M + mg) * N + ng));
            acc0[i2][j] = rsv[i2][j];

            acc00[i2][j] = 0ULL;
        }

    for (long long kt0 = t0; kt0 < t1; ++kt0) {
        const int k0 = (int)(kt0 * TK);
        if (kt0 != t0) __syncthreads();
        #pragma unroll
        for (int e = 0; e < AE / NT; ++e) {
            const int idx = tid + e * NT;
            const int kk = idx % TK, mm = idx / TK;
            const long long xo =
                (long long)(m0 + mm) * sxm + (long long)(k0 + kk) * sxk;
            const u64 x0 = (u64)xb0[xo], x1 = (u64)xb1[xo];
            sA[0][mm][kk] = (int64_t)x0;
            sA[1][mm][kk] = (int64_t)x1;
        }
#ifdef BMMD_DEC4
          if constexpr (DEC4) {
            bmmd_refresh_four<RNG, false, TK, TN>(mblk, seed_b,
                (u64)(m0 / TM) * (u64)(Bb * K * N) + (u64)((i * K + k0) * N + (n0 + tid)), tid, yb0, yb1,
                (long long)k0 * syk + (long long)n0 * syn, syk, syn, sB);
          } else
#endif
          if constexpr (mask_group_gain<RNG, 8>::value) {
            static_assert(NT == 32 && NT == TN, "the grain walk needs kk = tid, nn = e");
            typedef mask_group_t<RNG, 8> SB;
            const MaskBlock<SB> bblk = mask_group_blk<SB, RNG>::get(mblk);
            const int kk = tid;
            const unsigned long long eb =
                (unsigned long long)((i * K + (k0 + kk)) * N + n0);
            static_assert((BE / NT) % 8 == 0, "the grain walk takes whole groups");
            for (int g = 0; g < BE / NT; g += 8) {
                SB stb;
                mask_init_aligned(&stb, bblk, seed_b, eb + (unsigned long long)g);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int nn = g + j;
                    const long long yo =
                        (long long)(k0 + kk) * syk + (long long)(n0 + nn) * syn;
                    const u64 y0 = (u64)(int64_t)yb0[yo];
                    const u64 y1 = (u64)(int64_t)yb1[yo];
                    if (j) mask_next_index(&stb, bblk, seed_b, eb + (unsigned long long)nn);
                    const u64 bhi = (u64)curand(&stb);
                    const u64 blo = (u64)curand(&stb);
                    const u64 bv = (bhi << 32) | blo;
                    sB[0][kk][nn] = (int64_t)(y0 + bv);
                    sB[1][kk][nn] = (int64_t)(y1 - bv);
                }
            }
          } else {
            #pragma unroll 8
            for (int e = 0; e < BE / NT; ++e) {
                const int idx = tid + e * NT;
                const int nn = idx % TN, kk = idx / TN;
                const long long yo =
                    (long long)(k0 + kk) * syk + (long long)(n0 + nn) * syn;
                const u64 y0 = (u64)(int64_t)yb0[yo];
                const u64 y1 = (u64)(int64_t)yb1[yo];
                const u64 bv = bmmd_philox64<RNG>(mblk,
                    seed_b, (u64)((i * K + (k0 + kk)) * N + (n0 + nn)));
                sB[0][kk][nn] = (int64_t)(y0 + bv);
                sB[1][kk][nn] = (int64_t)(y1 - bv);
            }
          }
        __syncthreads();

        #pragma unroll 4
        for (int kk = 0; kk < TK; ++kk) {
            u64 va[RM], ve[RM];
            #pragma unroll
            for (int i2 = 0; i2 < RM; ++i2) {
                const int mm = ty + i2 * TY;
                va[i2] = (u64)sA[0][mm][kk];
                ve[i2] = (u64)sA[1][mm][kk];
            }
            u64 vb[RN], vd[RN];
            #pragma unroll
            for (int j = 0; j < RN; ++j) {
                const int nn = tx + j * TX;
                vb[j] = (u64)sB[0][kk][nn];
                vd[j] = (u64)sB[1][kk][nn];
            }
            #pragma unroll
            for (int i2 = 0; i2 < RM; ++i2)
                #pragma unroll
                for (int j = 0; j < RN; ++j)
                    BMMD_MAC(acc00[i2][j], va[i2], vb[j]);
            #pragma unroll
            for (int i2 = 0; i2 < RM; ++i2)
                #pragma unroll
                for (int j = 0; j < RN; ++j)
                    BMMD_MAC(acc0[i2][j], va[i2], vd[j]);
            #pragma unroll
            for (int i2 = 0; i2 < RM; ++i2)
                #pragma unroll
                for (int j = 0; j < RN; ++j)
                    BMMD_MAC(acc0[i2][j], ve[i2], vb[j]);
            #pragma unroll
            for (int i2 = 0; i2 < RM; ++i2)
                #pragma unroll
                for (int j = 0; j < RN; ++j)
                    BMMD_MAC(acc0[i2][j], ve[i2], vd[j]);
        }
    }

    #pragma unroll
    for (int i2 = 0; i2 < RM; ++i2) {
        const long long row = (long long)(m0 + ty + i2 * TY) * N + n0;
        #pragma unroll
        for (int j = 0; j < RN; ++j) {
            const int nn = tx + j * TX;
            u64* cell = zacc + i * M * N + row + nn;
            u64* cell1 = cell + Bb * M * N;
            atomicAdd(cell, acc00[i2][j]);
            atomicAdd(cell1, acc0[i2][j]);
            atomicAdd(cell1, 0ULL - rsv[i2][j]);
        }
    }
}

template <int TM, int TK, int RM, int RN, int MINB, bool YT, class RNG>
static bool bmmd_launch_rng(BmmdArgs const& A, cudaStream_t stream) {
    constexpr int TN = 32;
    constexpr int NT = (TM / RM) * (TN / RN);
    dim3 grid((unsigned)((A.M / TM) * (A.N / TN)), (unsigned)A.G, (unsigned)A.h);
    bmm_direct_kernel<TM, TN, TK, RM, RN, MINB, YT, true, false, false, true, RNG>
        <<<grid, NT, mask_smem<RNG>::words * sizeof(unsigned int), stream>>>(
        A.x, A.y, nullptr, nullptr, nullptr, nullptr, nullptr, A.z, A.h, A.G, A.M, A.K, A.N,
        A.sx0, A.sxg, A.sxm, A.sxk, A.sy0, A.syg, A.syk, A.syn,
        0ULL, A.seed_b, A.seed_rc, A.yrep, A.device_seeds, A.seed_offset,
        A.ts_k, A.ts_k2, A.cmul, A.seed_t, A.seed_t2);
    return true;
}

template <int TM, int TK, int RM, int RN, int MINB, bool YT>
static bool bmmd_launch(BmmdArgs const& A, cudaStream_t stream) {
    bool ok = false;
    MASKEDML_MASK_DISPATCH((
        ok = bmmd_launch_rng<TM, TK, RM, RN, MINB, YT, RNGSEL>(A, stream)));
    return ok;
}

template <int TM, int TK, int RM, int RN, int MINB>
static bool bmmd_run_hpc(bool yt, BmmdArgs const& A, cudaStream_t stream) {
    if (yt)
        return bmmd_launch<TM, TK, RM, RN, MINB, true>(
            A, stream);
    return bmmd_launch<TM, TK, RM, RN, MINB, false>(
        A, stream);
}

static u64* bmmd_splitk_scratch(size_t elems) {
    static u64* buf = nullptr;
    static size_t cap = 0;
    if (elems > cap) {
        if (buf) cudaFree(buf);
        if (cudaMalloc(&buf, elems * sizeof(u64)) != cudaSuccess) {
            (void)cudaGetLastError();
            buf = nullptr;
            cap = 0;
            return nullptr;
        }
        cap = elems;
    }
    return buf;
}

template <int TM, int RM, class RNG>
static bool bmmd_launch_splitk_rng(BmmdArgs const& A, int sk,
                                   cudaStream_t stream) {
    constexpr int MINB = 8;
    constexpr int RN = 1;
    constexpr int TK = 32;
    constexpr int TN = 32;
    constexpr int NT = (TM / RM) * (TN / RN);
    const long long n = A.h * A.G * A.M * A.N;
    u64* zacc = bmmd_splitk_scratch((size_t)(2 * n));
    if (!zacc) return false;
    const int threads = 256;
    const unsigned fb = (unsigned)((n + threads - 1) / threads);
    const size_t mask_bytes = mask_smem<RNG>::words * sizeof(unsigned int);
    bmmd_hpc_splitk_init_kernel<RNG><<<fb, threads, mask_bytes, stream>>>(
        zacc, n, A.seed_rc, A.device_seeds, A.seed_offset);
    dim3 grid((unsigned)((A.M / TM) * (A.N / TN)), (unsigned)A.G,
              (unsigned)(A.h * sk));
    bmm_direct_splitk_kernel<TM, TN, TK, RM, RN, MINB, false, true, RNG>
        <<<grid, NT, mask_bytes, stream>>>(
        A.x, A.y, zacc, A.h, A.G, A.M, A.K, A.N,
        A.sx0, A.sxg, A.sxm, A.sxk, A.sy0, A.syg, A.syk, A.syn,
        0ULL, A.seed_b, A.seed_rc, A.yrep, sk,
        A.device_seeds, A.seed_offset);
    bmmd_hpc_splitk_fin_kernel<RNG><<<fb, threads, mask_bytes, stream>>>(
        zacc, A.z, n, A.ts_k, A.ts_k2, A.cmul, A.seed_t, A.seed_t2,
        A.device_seeds, A.seed_offset + 2);
    return true;
}

template <int TM, int RM>
static bool bmmd_launch_splitk(BmmdArgs const& A, int sk, cudaStream_t stream) {
    bool ok = false;
    MASKEDML_MASK_DISPATCH((
        ok = bmmd_launch_splitk_rng<TM, RM, RNGSEL>(A, sk, stream)));
    return ok;
}

static int bmmd_pick(long long M, long long K, long long N,
                     long long h, long long G, bool yt) {
    if (M <= 0 || K <= 0 || N <= 0 || N % 32 != 0) return 0;
    if (M % 64 == 0 && K % 16 == 0) return 64;
    if (K % 32 != 0) return 0;
    if (yt && M < 32) {
        if (M % 4 == 0 && (M / 4) * (N / 32) * G * h >= 256) return 4;
        if (M % 2 == 0 && (M / 2) * (N / 32) * G * h >= 256) return 2;
    }
    return 1;
}

static int bmmd_splitk_pick(long long M, long long K, long long N,
                            long long h, long long G) {
    const long long kt = K / 32;
    if (K < 256) return 0;
    const long long ctas = M * (N / 32) * G * h;
    long long want = (8192 + ctas - 1) / ctas;
    const long long kcap = (kt + 7) / 8;
    if (kcap > want) want = kcap;
    if (want < 2) return 0;
    long long sk = 2;
    while (sk < want) sk <<= 1;
    if (sk > kt) sk = kt;
    if (sk > 65535 / h) sk = 65535 / h;
    return sk >= 2 ? (int)sk : 0;
}

bool bmm_direct_supported_impl(long long h, long long G, long long M,
                               long long K, long long N) {
    return h > 0 && G > 0 && h <= 65535 && G <= 65535 &&
           bmmd_pick(M, K, N, h, G, false) != 0;
}

int bmm_direct_hpc_launch(const int64_t* x, const int64_t* y, int64_t* z,
                          long long h, long long G, long long M, long long K,
                          long long N,
                          long long sx0, long long sxg, long long sxm,
                          long long sxk,
                          long long sy0, long long syg, long long syk,
                          long long syn,
                          unsigned long long seed_r,
                          unsigned long long seed_s, long long yrep,
                          const int64_t* device_seeds, long long seed_offset,
                          int ts_k, int ts_k2, long long cmul,
                          unsigned long long seed_t, unsigned long long seed_t2,
                          cudaStream_t stream) {
    if (!bmm_direct_supported_impl(h, G, M, K, N)) return 0;
    BmmdArgs A{x, y, z, h, G, M, K, N,
               sx0, sxg, sxm, sxk, sy0, syg, syk, syn,
               seed_r, seed_s, (int)yrep,
               device_seeds, seed_offset,
               ts_k, ts_k2, cmul, seed_t, seed_t2};
    const bool yt = (syn != 1);
    const int fold_code = (ts_k || cmul) ? 2 : 1;
    const int tile = bmmd_pick(M, K, N, h, G, yt);
    if (!yt && tile == 1) {
      const int sk = bmmd_splitk_pick(M, K, N, h, G);
      if (sk >= 2 && bmmd_launch_splitk<1, 1>(A, sk, stream))
        return fold_code;
    }
    switch (tile) {
    case 64: return bmmd_run_hpc<64, 16, 4, 2, 2>(yt, A, stream) ? fold_code : 0;
    case 4: return bmmd_launch<4, 32, 4, 1, 8, true>(A, stream) ? fold_code : 0;
    case 2: return bmmd_launch<2, 32, 2, 1, 8, true>(A, stream) ? fold_code : 0;
    case 1: return bmmd_run_hpc<1, 32, 1, 1, 8>(yt, A, stream) ? fold_code : 0;
    }
    return 0;
}

MASKEDML_AES_ROOT_DEFINE
