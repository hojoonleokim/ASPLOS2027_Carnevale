// Truncation gadgets
#pragma once
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdint>
#include "mask_stream.cuh"
#include "pini_short.cuh"
#if MASKEDML_TRUNC_VARIANT
#include "prior_trunc.cuh"
#endif

namespace ts {
typedef unsigned long long u64;

#if MASKEDML_TRUNC_VARIANT
// Prior truncations for the next-token column of Table 2 (1: Goubin, 2: Coron et al., 3: Athanasiou et al.)
__device__ __forceinline__ u64 ts_variant_salt() {
    return ((u64)blockIdx.x << 16) ^ ((u64)blockIdx.y << 32) ^ ((u64)blockIdx.z << 48) ^ (u64)threadIdx.x;
}

__device__ __forceinline__ void ts_variant_dev(unsigned int w, u64 x0, u64 x1, int k, u64* q0, u64* q1) {
    auto ls = prior_trunc::make_local_stream(w, ts_variant_salt());
#if MASKEDML_TRUNC_VARIANT == 1
    prior_trunc::exact_trunc_dev<false, 21>(&ls, x0, x1, k, q0, q1);
#elif MASKEDML_TRUNC_VARIANT == 2
    prior_trunc::exact_trunc_dev<true, 63>(&ls, x0, x1, k, q0, q1);
#elif MASKEDML_TRUNC_VARIANT == 3
    u64 y0, y1;
    prior_trunc::local_tz_pair(x0, x1, k, &y0, &y1);
    const u64 r = prior_trunc::draw_u64(&ls);
    *q0 = prior_trunc::op_add(y0, r);
    *q1 = prior_trunc::op_sub(y1, r);
#else
#error "Unknown MASKEDML_TRUNC_VARIANT (expected 0, 1, 2, or 3)"
#endif
}

// Values up to 2^63 (RMSNorm and reciprocal). The share-local truncation of Athanasiou et al. often wraps there, so 3 is exact here.
__device__ __forceinline__ void ts_variant_wide_dev(unsigned int w, u64 x0, u64 x1, int k, u64* q0, u64* q1) {
    auto ls = prior_trunc::make_local_stream(w, ts_variant_salt());
#if MASKEDML_TRUNC_VARIANT == 2
    prior_trunc::exact_trunc_dev<true, 63>(&ls, x0, x1, k, q0, q1);
#else
    prior_trunc::exact_trunc_dev<false, 21>(&ls, x0, x1, k, q0, q1);
#endif
}

__device__ __forceinline__ void ts_variant_mode(unsigned int w, u64 x0, u64 x1, int k, int mode, u64* q0, u64* q1) {
    if (mode == 1) {
#if MASKEDML_TRUNC_VARIANT == 3
        ts_variant_dev(w, x0, x1, k, q0, q1);
#else
        u64 p0, p1;
        ts_variant_dev(w, 0ULL - x0, 0ULL - x1, k, &p0, &p1);
        *q0 = 0ULL - p0;
        *q1 = 0ULL - p1;
#endif
    } else if (mode == 3) {
        ts_variant_dev(w, x0 + (1ULL << (k - 1)), x1, k, q0, q1);
    } else {
        ts_variant_dev(w, x0, x1, k, q0, q1);
    }
}
#endif

constexpr u64 TS_SEED_DOMAIN = 0x7C61C0DE5EEDULL;

struct Share { u64 s0, s1; };

template <class RNG>
__device__ __forceinline__ u64 ts_rnd64(RNG* st) {
    return ((u64)curand(st) << 32) | curand(st);
}

template <int G, bool R>
__device__ __forceinline__ u64 ts_rnd64(maskedml_philox::PhiloxStreamG<G, R>* st) {
    return maskedml_philox::random_u64(st);
}

template <bool NOINLINE_REFILL>
__device__ __forceinline__ u64 ts_rnd64(maskedml_philox::PhiloxContStream<NOINLINE_REFILL>* st) {
    return maskedml_philox::random_u64(st);
}

__device__ __forceinline__ u64 ts_opaque_xor_u64(u64 a, u64 b) {
    u64 r;
    asm volatile("xor.b64 %0, %1, %2;" : "=l"(r) : "l"(a), "l"(b));
    return r;
}

__device__ __forceinline__ Share ts_b2a(u64 rbit, u64 rrbbit, u64 rr,
                                        u64 x0, u64 x1) {
    const u64 rA0 = rbit - rr;
    // From sm_110 on, the compiler would combine the shares before the mask
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1100
    const u64 rB0 = rbit ^ rrbbit;
    const u64 z = (x0 ^ rB0) ^ (x1 ^ rrbbit);
#else
    const u64 rB0 = ts_opaque_xor_u64(rbit, rrbbit);
    const u64 m0  = ts_opaque_xor_u64(x0, rB0);
    const u64 m1  = ts_opaque_xor_u64(x1, rrbbit);
    const u64 z   = ts_opaque_xor_u64(m0, m1);
#endif
    Share out;
    out.s0 = z ? (1ULL - rA0) : rA0;
    out.s1 = z ? (0ULL - rr) : rr;
    return out;
}

template <class RNG>
__device__ __forceinline__ void ts_core(RNG* st,
                                        u64 c, u64 r, int k,
                                        u64* q0, u64* q1) {
#ifdef MASKEDML_ENABLE_HW_LOWERING
    if constexpr (std::is_same<RNG, HwFifoStream>::value) {
        (void)k;
        unsigned int rw, rng_hi, rng_lo;
        hwfifo_pop3(st, rw, rng_hi, rng_lo);
        unsigned int cl, ch, rl, rh;
        hw64_split(c, cl, ch);
        hw64_split(r, rl, rh);
        *q0 = hw64_masktrunc4(cl, rw, rh, rng_lo);
        *q1 = hw64_masktrunc4(rl, rw, ch, rng_hi);
        return;
    }
#endif
    const u64 lowmask = (1ULL << 63) - 1ULL;
    const int sh = 63 - k;
    const u64 cp = (c & lowmask) >> k;
    const u64 rp = (r & lowmask) >> k;
    const u64 u = c >> 63;
    const u64 v = r >> 63;
    const u64 rw = (u64)curand(st);           // two 1-bit masks
    const u64 rr = ts_rnd64(st);              // 64-bit mask
    const Share carry = ts_b2a(rw & 1ULL, (rw >> 1) & 1ULL, rr, u, v);
    *q0 = cp + (carry.s0 << sh);
    *q1 = (0ULL - rp) + (carry.s1 << sh);
}

// x in [0, 2^63): floor(x/2^k) + {0,1}.
template <class RNG>
__device__ __forceinline__ void ts_nonneg(RNG* st,
                                          u64 x0, u64 x1, int k,
                                          u64* q0, u64* q1) {
#if MASKEDML_TRUNC_VARIANT
    const unsigned int w = (unsigned int)curand(st);
    (void)ts_rnd64(st);
    ts_variant_dev(w, x0, x1, k, q0, q1);
#else
    ts_core(st, x0, 0ULL - x1, k, q0, q1);
#endif
}

template <class RNG>
// x in (-2^63, 0): trunc(x/2^k) + {-1,0} -- the nonneg form on -x, negated.
__device__ __forceinline__ void ts_strictneg(RNG* st,
                                             u64 x0, u64 x1, int k,
                                             u64* q0, u64* q1) {
#if MASKEDML_TRUNC_VARIANT
    const unsigned int w = (unsigned int)curand(st);
    (void)ts_rnd64(st);
    ts_variant_mode(w, x0, x1, k, 1, q0, q1);
#else
    u64 p0, p1;
    ts_core(st, 0ULL - x0, x1, k, &p0, &p1);   // shares of -x: (-x0, -x1)
    *q0 = 0ULL - p0;
    *q1 = 0ULL - p1;
#endif
}

// |x| < 2^62 (mixed sign)
template <class RNG>
__device__ __forceinline__ void ts_biased(RNG* st,
                                          u64 x0, u64 x1, int k,
                                          u64* q0, u64* q1) {
#if MASKEDML_TRUNC_VARIANT
    const unsigned int w = (unsigned int)curand(st);
    (void)ts_rnd64(st);
    ts_variant_dev(w, x0, x1, k, q0, q1);
#else
    const u64 bias = 1ULL << 62;
    ts_core(st, x0 + bias, 0ULL - x1, k, q0, q1);
    *q0 -= bias >> k;
#endif
}

// Rounds to the nearest value
template <class RNG>
__device__ __forceinline__ void ts_biased_rtn(RNG* st,
                                              u64 x0, u64 x1, int k,
                                              u64* q0, u64* q1) {
    ts_biased(st, x0 + (1ULL << (k - 1)), x1, k, q0, q1);
}

static const int TS1_MAX_K = 29;
__device__ __forceinline__ void ts1_nonneg(unsigned int w, u64 x0, u64 x1, int k, u64* q0, u64* q1) {
#if MASKEDML_TRUNC_VARIANT
    ts_variant_dev(w, x0, x1, k, q0, q1);
#else
    maskedml::pshort::ts1_core((u64)x0, (u64)(0ULL - x1), k, w, q0, q1);
#endif
}
__device__ __forceinline__ void ts1_biased(unsigned int w, u64 x0, u64 x1, int k, u64* q0, u64* q1) {
#if MASKEDML_TRUNC_VARIANT
    ts_variant_dev(w, x0, x1, k, q0, q1);
#else
    const u64 bias = 1ULL << 62;
    maskedml::pshort::ts1_core((u64)(x0 + bias), (u64)(0ULL - x1), k, w, q0, q1);
    *q0 -= bias >> k;
#endif
}
template <class RNG>
__device__ __forceinline__ void ts1_biased_st(RNG* st, u64 x0, u64 x1, int k, u64* q0, u64* q1) {
    if constexpr (mask_hw_lowered<RNG>::value) ts_biased(st, x0, x1, k, q0, q1);
    else ts1_biased(curand(st), x0, x1, k, q0, q1);
}
template <class RNG>
__device__ __forceinline__ void ts1_nonneg_st(RNG* st, u64 x0, u64 x1, int k, u64* q0, u64* q1) {
    if constexpr (mask_hw_lowered<RNG>::value) ts_nonneg(st, x0, x1, k, q0, q1);
    else ts1_nonneg(curand(st), x0, x1, k, q0, q1);
}
template <class RNG>
__device__ __forceinline__ void ts1_nonneg_wide_st(RNG* st, u64 x0, u64 x1, int k, u64* q0, u64* q1) {
#if MASKEDML_TRUNC_VARIANT
    ts_variant_wide_dev(curand(st), x0, x1, k, q0, q1);
#else
    ts1_nonneg_st(st, x0, x1, k, q0, q1);
#endif
}

template <class RNG>
__device__ __forceinline__ void ts_biased_pair(const MaskBlock<RNG>& mblk,
                                                u64 seed, u64 key,
                                                u64 x0, u64 x1, int k,
                                                long long* q0,
                                                long long* q1) {
    RNG st;
    mask_init(&st, mblk, seed, key, 0);
    u64 a0, a1;
    ts_biased(&st, x0, x1, k, &a0, &a1);
    *q0 = static_cast<long long>(a0);
    *q1 = static_cast<long long>(a1);
}

template <class RNG, int MAX_ELEMS>
__device__ __forceinline__ void ts_cta_fill_masks(
        unsigned int* __restrict__ s_ts,
        const MaskBlock<RNG>& mblk,
        u64 seed,
        u64 chunk_id,
        int n_elems) {
    constexpr int BW = mask_block_words<RNG>::value;
    static_assert((MAX_ELEMS * 3) % 16 == 0 && (MAX_ELEMS * 3) % BW == 0,
                  "MAX_ELEMS * 3 must be divisible by 16 and mask_block_words<RNG>");
    constexpr int BLKS_PER_CHUNK = (MAX_ELEMS * 3) / BW;
    const int n_blks = (n_elems > 0) ? ((n_elems * 3 + BW - 1) / BW) : 0;
    const u64 blk_base = chunk_id * (u64)BLKS_PER_CHUNK;
    for (int b = (int)threadIdx.x; b < n_blks; b += (int)blockDim.x) {
        RNG st;
        mask_init(&st, mblk, seed, blk_base + (u64)b, 0);
        unsigned int* dst = s_ts + b * BW;
#pragma unroll
        for (int j = 0; j < BW; ++j) {
            dst[j] = curand(&st);
        }
    }
    __syncthreads();
}

}  // namespace ts
