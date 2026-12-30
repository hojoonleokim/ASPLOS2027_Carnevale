// ReLU
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdint>
#include "trunc_ts.cuh"
#include "pini_binary.cuh"
#include "pini_ltz.cuh"
#include "aes_root.cuh"
#include "mask_stream.cuh"

using namespace maskedml::pini;

struct FastDiv64 {
    long long d;
    unsigned long long mul;
    int sh;
};

static inline FastDiv64 make_fast_div64(long long d) {
    FastDiv64 fd;
    if (d <= 1) { fd.d = 1; fd.mul = 0ULL; fd.sh = 0; return fd; }
    fd.d = d;
    unsigned long long ud = (unsigned long long)d;
    if ((ud & (ud - 1ULL)) == 0ULL) {
        fd.mul = 0ULL;
        fd.sh = __builtin_ctzll(ud);
        return fd;
    }
    int l = 63 - __builtin_clzll(ud);
    unsigned __int128 num = ((unsigned __int128)1 << (64 + l));
    fd.mul = (unsigned long long)((num + (unsigned __int128)ud - 1) / (unsigned __int128)ud);
    fd.sh = l;
    return fd;
}

__device__ __forceinline__ void fast_divmod64(
        long long n, const FastDiv64& fd, long long& q, long long& r) {
    if (fd.mul == 0ULL) {
        q = (long long)((unsigned long long)n >> fd.sh);
        r = n & (fd.d - 1LL);
    } else {
        q = (long long)(__umul64hi((unsigned long long)n, fd.mul) >> fd.sh);
        r = n - q * fd.d;
    }
}

__device__ __forceinline__ unsigned long long resolve_seed(
        unsigned long long host_seed, const int64_t* device_seeds,
        long long seed_offset) {
    return device_seeds
        ? (unsigned long long)device_seeds[seed_offset]
        : host_seed;
}

template <class RNG>
__device__ __forceinline__ Share relu_select(RNG* st,
                                             u64 x0, u64 x1, u64 s0, u64 s1) {
    Share o;
    pini_mul1(st, x0, x1, 1ULL - s0, 0ULL - s1, &o.s0, &o.s1);
    return o;
}

template <int LANES, class ST>
__device__ __forceinline__ void relu_short(ST* st, u64 (&v0)[LANES], u64 (&v1)[LANES],
                                           const u64 (&a0)[LANES], const u64 (&a1)[LANES], int gap_k, int preshift,
                                           Share (&r)[LANES]) {
    constexpr int NBITS = 64 / LANES;
    if constexpr (LANES == 1 || (NBITS == 32 && !mask_hw_lowered<ST>::value)) {
        #pragma unroll
        for (int L = 0; L < LANES; ++L) {
            ts::u64 q0, q1;
            ts::ts1_biased_st(st, (ts::u64)v0[L], (ts::u64)v1[L], gap_k, &q0, &q1);
            v0[L] = (u64)q0 + a0[L];
            v1[L] = (u64)q1 + a1[L];
            const u64 e0 = (u64)((long long)(v0[L]) >> preshift);
            const u64 e1 = (u64)((long long)v1[L] >> preshift);
            const Share sgn = ltz_st<NBITS>(st, e0, e1);
            r[L] = relu_select(st, v0[L], v1[L], sgn.s0, sgn.s1);
        }
    } else {
        u64 e0[LANES], e1[LANES], s0[LANES], s1[LANES];
        #pragma unroll
        for (int L = 0; L < LANES; ++L) {
            ts::u64 q0, q1;
            ts::ts1_biased_st(st, (ts::u64)v0[L], (ts::u64)v1[L], gap_k, &q0, &q1);
            v0[L] = (u64)q0 + a0[L];
            v1[L] = (u64)q1 + a1[L];
            e0[L] = (u64)((long long)(v0[L]) >> preshift);
            e1[L] = (u64)((long long)v1[L] >> preshift);
        }
        ltz_lanes_st<LANES, NBITS>(st, e0, e1, s0, s1);
        #pragma unroll
        for (int L = 0; L < LANES; ++L) {
            r[L] = relu_select(st, v0[L], v1[L], s0[L], s1[L]);
        }
    }
}

template <class RNG> struct relu_stream {
    RNG st;
    __device__ __forceinline__ relu_stream(const MaskBlock<RNG>& mblk, u64 seed, u64 index) { mask_init(&st, mblk, seed, index, 0); }
};
template <int G, bool R> struct relu_stream<maskedml_philox::PhiloxStreamG<G, R>> {
    maskedml_philox::PhiloxContStream<false> st;
    __device__ __forceinline__ relu_stream(const MaskBlock<maskedml_philox::PhiloxStreamG<G, R>>&, u64 seed, u64 index) { st.init(seed, index); }
};

template <int LANES, bool TREE, class RNG>
__global__ void relu_ts_kernel_packed_cl(const int64_t* __restrict__ x,
                                          const int64_t* __restrict__ rs,
                                          int64_t* __restrict__ out,
                                          long long N, long long F, long long C,
                                          long long words_per_row, long long S_lanes,
                                          FastDiv64 fd_wpr, FastDiv64 fd_C,
                                          int preshift,
                                          unsigned long long seed,
                                          int gap_k, unsigned long long gap_seed,
                                          const int64_t* __restrict__ gap_bias,
                                          const int64_t* __restrict__ device_seeds,
                                          long long seed_offset) {
    static_assert(TREE, "TREE must be true");
    (void)gap_seed;
    MaskBlock<RNG> mblk;
    const long long u = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (u >= N * words_per_row) return;
    long long i, rw, t, c;
    fast_divmod64(u, fd_wpr, i, rw);
    fast_divmod64(rw, fd_C, t, c);
    const long long wcol = c * S_lanes + t;

    u64 v0[LANES], v1[LANES], a0[LANES], a1[LANES];
    const u64 gbias = gap_bias ? (u64)gap_bias[c] : 0ULL;
    #pragma unroll
    for (int L = 0; L < LANES; ++L) {
        const long long m = (t * LANES + L) * C + c;
        v0[L] = (u64)x[i * F + m];
        v1[L] = (u64)x[(i + N) * F + m];
        a0[L] = gbias;
        a1[L] = 0;
        if (rs) {
            a0[L] += (u64)rs[i * F + m];
            a1[L] += (u64)rs[(i + N) * F + m];
        }
    }
    relu_stream<RNG> rs_(mblk, resolve_seed(seed, device_seeds, seed_offset + 1), (u64)(i * words_per_row + wcol));
    Share r[LANES];
    relu_short<LANES>(&rs_.st, v0, v1, a0, a1, gap_k, preshift, r);
    #pragma unroll
    for (int L = 0; L < LANES; ++L) {
        const long long m = (t * LANES + L) * C + c;
        out[i * F + m] = (int64_t)r[L].s0;
        out[(i + N) * F + m] = (int64_t)r[L].s1;
    }
}

void relu_ts_cuda_launch_packed_cl(const int64_t* x, const int64_t* rs, int64_t* out,
                                    long long N, long long F, long long C, int preshift,
                                    unsigned long long seed,
                                    int gap_k, unsigned long long gap_seed,
                                    const int64_t* gap_bias,
                                    const int64_t* device_seeds, long long seed_offset,
                                    cudaStream_t stream) {
    // two 32-bit lanes per word
    long long words_per_row = F / 2;
    long long S_lanes = (F / C) / 2;
    long long total_words = N * words_per_row;
    int threads = 256;
    long long blocks = (total_words + threads - 1) / threads;
    FastDiv64 fd_wpr = make_fast_div64(words_per_row);
    FastDiv64 fd_C = make_fast_div64(C);
    MASKEDML_MASK_DISPATCH((
        relu_ts_kernel_packed_cl<2, true, RNGSEL><<<(unsigned int)blocks, threads,
            mask_smem<RNGSEL>::words * sizeof(unsigned int), stream>>>(
            x, rs, out, N, F, C, words_per_row, S_lanes,
            fd_wpr, fd_C, preshift, seed, gap_k, gap_seed,
            gap_bias, device_seeds, seed_offset)));
}

MASKEDML_AES_ROOT_DEFINE
