// Token embedding: one-hot vectors of masked token numbers
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <stdint.h>
#include "pini_ltz.cuh"
#include "aes_root.cuh"
#include "mask_stream.cuh"
#include "mask_walk.cuh"

namespace pg = maskedml::pini;
using Share = pg::Share;
using pg::TREE_PLAIN;
using pg::TREE_PACK;

typedef unsigned long long u64;

static const int EMBED_A_COLS = 992;
template <class RNG> struct embed_a_blocks {
    static const int BW = mask_block_words<RNG>::value;
    static const int value = (EMBED_A_COLS + 3 * BW - 3) / BW;      // 64 (ChaCha20), 250 (AES, Philox)
};

template <typename UT, class RNG>
__global__ void embed_stage_a_kernel(const int64_t* __restrict__ i0,
                                     const int64_t* __restrict__ i1,
                                     UT* __restrict__ u,
                                     long long M, long long L, long long Kp,
                                     unsigned long long seed, long long t_base,
                                     int omega, const int64_t* device_seeds,
                                     long long seed_offset) {
    constexpr int BW = mask_block_words<RNG>::value;
    constexpr int N = EMBED_A_COLS;
    constexpr int NB = embed_a_blocks<RNG>::value;
    MaskBlock<RNG> mblk;
    __shared__ __align__(16) unsigned int s_w[NB * BW];
    if (device_seeds != nullptr) seed = (u64)device_seeds[seed_offset];
    const int nch = (int)((Kp + N - 1) / N);
    const long long t = (long long)(blockIdx.x / (unsigned int)nch);
    const int k0 = (int)(blockIdx.x % (unsigned int)nch) * N;
    if (t >= M) return;
    const int n = (int)Kp - k0 < N ? (int)Kp - k0 : N;       // columns to write
    const int nl = (int)L - k0 < n ? (int)L - k0 : n;
    const int tid = (int)threadIdx.x, T = (int)blockDim.x, Li = (int)L;
    const unsigned int mask = omega >= 32 ? ~0u : ((1u << omega) - 1u);
    const long long z0 = i0[t] - (long long)k0;
    UT* const ur = u + t * Kp + k0;
    if constexpr (mask_is_hwfifo<RNG>::value) {              // a fresh word per entry, in place
        RNG st;
        mask_init(&st, mblk, seed, (u64)(t_base + t) * (u64)Kp + (u64)(k0 + tid), 0);
        for (int i = tid; i < n; i += T) {
            unsigned int v = 0;
            if (i < nl) v = ((unsigned int)((long long)i == z0) - (curand(&st) & mask)) & mask;
            ur[i] = (UT)v;
        }
        return;
    }
    int m0 = k0 + (int)i1[t];
    m0 -= (m0 >= Li) ? Li : 0;
    const int a = m0 % BW;
    const int n1 = Li - m0 < nl ? Li - m0 : nl;              // columns before the wrap
    const int nb1 = (a + n1 + BW - 1) / BW;                  // blocks before the wrap
    const u64 row = (u64)(t_base + t) * (u64)(Kp / BW);      // Kp % 16 == 0
    const int nb = nl > 0 ? (nl + 3 * BW - 3) / BW : 0;      // public
    for (int b = tid; b < nb; b += T) {
        const int q = b < nb1 ? m0 / BW + b : b - nb1;
        RNG st;
        mask_init(&st, mblk, seed, row + (u64)q, 0);
        unsigned int w[BW];
#pragma unroll
        for (int i = 0; i < BW; ++i) w[i] = curand(&st);
#pragma unroll
        for (int i = 0; i < BW; i += 4)
            *(uint4*)(s_w + b * BW + i) = make_uint4(w[i], w[i + 1], w[i + 2], w[i + 3]);
    }
    __syncthreads();
    for (int i = tid; i < n; i += T) {
        unsigned int v = 0;
        if (i < nl) {
            const int at = i < n1 ? a + i : nb1 * BW + (i - n1);
            const unsigned int rho = s_w[at] & mask;
            const unsigned int c = (unsigned int)((long long)i == z0);   // [k == i0], a select
            v = (c - rho) & mask;
        }
        ur[i] = (UT)v;
    }
}

static const int EMBED_B_COLS = 1024;

// Four entries of the columns c
template <bool LIMBS>
__device__ __forceinline__ void embed_planes4(const unsigned int (&v)[4], unsigned int (&p)[4]) {
    const unsigned int l0 = __byte_perm(v[0], v[1], 0x5140), l1 = __byte_perm(v[2], v[3], 0x5140);   // b0 b0 b1 b1
    const unsigned int h0 = __byte_perm(v[0], v[1], 0x7362), h1 = __byte_perm(v[2], v[3], 0x7362);   // b2 b2 b3 b3
    p[0] = __byte_perm(l0, l1, 0x5410) ^ 0x80808080u;
    p[1] = __byte_perm(l0, l1, 0x7632) ^ 0x80808080u;
    p[2] = __byte_perm(h0, h1, 0x5410) ^ 0x80808080u;
    p[3] = __byte_perm(h0, h1, 0x7632) ^ 0x80808080u;
}

template <typename UT, bool LIMBS, class RNG>
__global__ void embed_stage_b_kernel(const UT* __restrict__ u,
                                     const int64_t* __restrict__ i1,
                                     int64_t* __restrict__ w,
                                     int8_t* __restrict__ limbs,
                                     long long M, long long nrows,
                                     long long L, long long Kp,
                                     long long j0, long long Kc,
                                     unsigned long long seed, long long t_base,
                                     int NL, int omega,
                                     const int64_t* device_seeds,
                                     long long seed_offset) {
    constexpr int BW = mask_block_words<RNG>::value;
    constexpr int N = EMBED_B_COLS;
    MaskBlock<RNG> mblk;
    if (device_seeds != nullptr) seed = (u64)device_seeds[seed_offset];
    const int nch = (int)((Kc + N - 1) / N);
    const long long r = (long long)(blockIdx.x / (unsigned int)nch);
    const int c0 = (int)(blockIdx.x % (unsigned int)nch) * N;
    const int n = (int)Kc - c0 < N ? (int)Kc - c0 : N;
    const int tid = (int)threadIdx.x, T = (int)blockDim.x, Li = (int)L;
    const unsigned int mask = omega >= 32 ? ~0u : ((1u << omega) - 1u);
    const long long plane = nrows * Kc;
    if (r >= nrows) return;
    if (r < M) {
        const int s1 = (int)i1[r];
        const UT* const ur = u + r * Kp;
        for (int c = 4 * tid; c < n; c += 4 * T) {
            const int j = (int)j0 + c0 + c;
            unsigned int v[4], p[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int k = j + i - s1;
                k += (k < 0) ? Li : 0;                       // inside [0, Kp) also for a pad column
                const unsigned int x = (unsigned int)ur[k] & mask;   // an already-masked word
                v[i] = (j + i < Li) ? x : 0u;
            }
            const long long e = r * Kc + c0 + c;
            embed_planes4<LIMBS>(v, p);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (i < NL) *(unsigned int*)(limbs + i * plane + e) = i < 4 ? p[i & 3] : 0x80808080u;
        }
    } else {
        const u64 row = (u64)(t_base + r - M) * (u64)(Kp / BW);
        for (int c = BW * tid; c < n; c += BW * T) {
            const int j = (int)j0 + c0 + c;
            if (j >= Li) {                                   // public pad: no draw
                for (int i = 0; i < BW; i += 4) {
                    const long long e = r * Kc + c0 + c + i;
                    for (int q = 0; q < NL; ++q) *(unsigned int*)(limbs + q * plane + e) = 0x80808080u;
                }
                continue;
            }
            RNG st;
            mask_init(&st, mblk, seed, row + (u64)(j / BW), 0);
            unsigned int g[4][4];
            unsigned int v[4];
#pragma unroll
            for (int i = 0; i < BW; i += 4) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const unsigned int x = curand(&st) & mask;
                    v[q] = (j + i + q < Li) ? x : 0u;
                }
                const long long e = r * Kc + c0 + c + i;
                embed_planes4<LIMBS>(v, g[i / 4]);
                if constexpr (BW == 4) {
#pragma unroll
                    for (int q = 0; q < 8; ++q)
                        if (q < NL) *(unsigned int*)(limbs + q * plane + e) = q < 4 ? g[0][q & 3] : 0x80808080u;
                }
            }
            if constexpr (BW == 16) {
                const long long e = r * Kc + c0 + c;
#pragma unroll
                for (int q = 0; q < 8; ++q)
                    if (q < NL)
                        *(uint4*)(limbs + q * plane + e) = q < 4
                            ? make_uint4(g[0][q & 3], g[1][q & 3], g[2][q & 3], g[3][q & 3])
                            : make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            }
        }
    }
}

template <class RNG> static int embed_threads(long long tokens) {
    return mask_smem<RNG>::words != 0 ? 128 : tokens <= 4 ? 256 : 64;
}

void embed_stage_a_launch(const int64_t* i0, const int64_t* i1, int32_t* u,
                          long long M, long long L, long long Kp,
                          unsigned long long seed, long long t_base, int omega,
                          const int64_t* device_seeds, long long seed_offset,
                          cudaStream_t stream) {
    const long long blocks = M * ((Kp + EMBED_A_COLS - 1) / EMBED_A_COLS);
    MASKEDML_MASK_DISPATCH((
        embed_stage_a_kernel<int32_t, RNGSEL>
            <<<(unsigned)blocks, embed_threads<RNGSEL>(M), mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
            i0, i1, u, M, L, Kp, seed, t_base, omega, device_seeds, seed_offset)));
}

void embed_stage_b_launch(const int32_t* u,
                          const int64_t* i1,
                          int8_t* limbs, long long M, long long nrows,
                          long long L, long long Kp, long long j0, long long Kc,
                          unsigned long long seed, long long t_base, int NL,
                          int omega,
                          const int64_t* device_seeds, long long seed_offset,
                          cudaStream_t stream) {
    const long long blocks = nrows * ((Kc + EMBED_B_COLS - 1) / EMBED_B_COLS);
    MASKEDML_MASK_DISPATCH((
        embed_stage_b_kernel<int32_t, true, RNGSEL>
            <<<(unsigned)blocks, embed_threads<RNGSEL>(M > 0 ? M : nrows), mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
            u, i1, nullptr, limbs, M, nrows, L, Kp, j0, Kc, seed, t_base, NL, omega, device_seeds, seed_offset)));
}

// Conversion from omega-bit to 64-bit shares
struct EmbedLiftArgs {
    const int64_t* __restrict__ o0;
    const int64_t* __restrict__ o1;
    int64_t* __restrict__ d0;
    int64_t* __restrict__ d1;
    int omega, bits;
};
template <int NBITS> struct EmbedLiftElem {
    const EmbedLiftArgs& p;
    struct In { u64 o0, o1; };
    __device__ __forceinline__ In load(long long e) const { return In{(u64)p.o0[e], (u64)p.o1[e]}; }
    template <class ST> __device__ __forceinline__ void operator()(ST* st, long long e, const In& v) const {
        const u64 mask = (1ULL << p.omega) - 1ULL;
        const u64 off = 1ULL << (p.bits - 1);
        const u64 a = (v.o0 + off) & mask;       // share-local + public offset
        const u64 b = v.o1 & mask;
        const int sh = NBITS - 1 - p.omega;      // (a + b) << sh < 2^NBITS
        const Share c = pg::ltz_st<NBITS>(st, a << sh, b << sh);   // shares of the carry
        p.d0[e] = (int64_t)(a - (c.s0 << p.omega) - off);
        p.d1[e] = (int64_t)(b - (c.s1 << p.omega));
    }
};
template <class RNG, int NBITS> struct embed_lift_group {
    static const int W = NBITS == 32 ? 5 : 8;
    static const int value = mask_is_hwfifo<RNG>::value ? 1 : walk_group<RNG, W>::value;
};
template <int NBITS, class RNG>
__global__ void embed_lift_kernel(const int64_t* __restrict__ o0,
                                  const int64_t* __restrict__ o1,
                                  int64_t* __restrict__ d0,
                                  int64_t* __restrict__ d1,
                                  long long M, long long H, int omega, int bits,
                                  unsigned long long seed, long long t_base,
                                  const int64_t* device_seeds,
                                  long long seed_offset) {
    MaskBlock<RNG> mblk;
    if (device_seeds != nullptr) seed = (u64)device_seeds[seed_offset];
    const EmbedLiftArgs a{o0, o1, d0, d1, omega, bits};
    typedef embed_lift_group<RNG, NBITS> Gr;
    mask_walk<RNG, Gr::value, Gr::W>(
        mblk, seed, blockIdx.x, M * H, EmbedLiftElem<NBITS>{a}, (u64)t_base * (u64)H);
}

void embed_lift_launch(const int64_t* o0, const int64_t* o1, int64_t* d0,
                       int64_t* d1, long long M, long long H, int omega,
                       int bits, unsigned long long seed, long long t_base,
                       const int64_t* device_seeds, long long seed_offset,
                       cudaStream_t stream) {
    MASKEDML_MASK_DISPATCH(({
        const WalkGrid g = walk_grid<RNGSEL>(M * H, embed_lift_group<RNGSEL, 32>::value);
        embed_lift_kernel<32, RNGSEL><<<g.blocks, g.threads,
            mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
            o0, o1, d0, d1, M, H, omega, bits, seed, t_base,
            device_seeds, seed_offset);
    }));
}

MASKEDML_AES_ROOT_DEFINE
