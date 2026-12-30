// AES-128 in counter mode (device)
#pragma once
#include <cstdint>
#include "aes_ttable.h"
#define MML_MASK_ZERO_BIT (1ULL << 62)

namespace maskedml_aes {
typedef unsigned int u32;
typedef unsigned long long u64;

static const int AES_T_STRIDE = 256;

__device__ __forceinline__ u32 aes_t0(const u32* sT, u32 b) { return sT[b]; }
__device__ __forceinline__ u32 aes_t1(const u32* sT, u32 b) { return sT[AES_T_STRIDE + b]; }
__device__ __forceinline__ u32 aes_t2(const u32* sT, u32 b) { return sT[2 * AES_T_STRIDE + b]; }
__device__ __forceinline__ u32 aes_t3(const u32* sT, u32 b) { return sT[3 * AES_T_STRIDE + b]; }

// One block: 128 bits of the key stream
__device__ __forceinline__ void aes_ctr_u128(const u32* __restrict__ rk,
                                             const u32* __restrict__ sT,
                                             u32 c0, u32 c1, u32 c2, u32 c3,
                                             u64* lo, u64* hi);

__device__ __forceinline__ void aes_ctr_u128(const u32* __restrict__ rk,
                                             const u32* __restrict__ sT,
                                             u32 c0, u32 c1, u32 c2, u32 c3,
                                             u64* lo, u64* hi) {
    u32 s0 = c0 ^ rk[0], s1 = c1 ^ rk[1], s2 = c2 ^ rk[2], s3 = c3 ^ rk[3];
    u32 t0, t1, t2, t3;
    #pragma unroll
    for (int r = 1; r < 10; ++r) {
        const u32* k = rk + 4 * r;
        t0 = aes_t0(sT,(s0>>24)&0xff) ^ aes_t1(sT,(s1>>16)&0xff) ^ aes_t2(sT,(s2>>8)&0xff) ^ aes_t3(sT,s3&0xff) ^ k[0];
        t1 = aes_t0(sT,(s1>>24)&0xff) ^ aes_t1(sT,(s2>>16)&0xff) ^ aes_t2(sT,(s3>>8)&0xff) ^ aes_t3(sT,s0&0xff) ^ k[1];
        t2 = aes_t0(sT,(s2>>24)&0xff) ^ aes_t1(sT,(s3>>16)&0xff) ^ aes_t2(sT,(s0>>8)&0xff) ^ aes_t3(sT,s1&0xff) ^ k[2];
        t3 = aes_t0(sT,(s3>>24)&0xff) ^ aes_t1(sT,(s0>>16)&0xff) ^ aes_t2(sT,(s1>>8)&0xff) ^ aes_t3(sT,s2&0xff) ^ k[3];
        s0=t0; s1=t1; s2=t2; s3=t3;
    }
    const u32* k = rk + 40;
    #define MASKEDML_AES_SB(w) ((sT[(w)] >> 16) & 0xffu)
    t0 = (MASKEDML_AES_SB((s0>>24)&0xff)<<24) | (MASKEDML_AES_SB((s1>>16)&0xff)<<16)
       | (MASKEDML_AES_SB((s2>>8)&0xff)<<8)   |  MASKEDML_AES_SB(s3&0xff);
    t1 = (MASKEDML_AES_SB((s1>>24)&0xff)<<24) | (MASKEDML_AES_SB((s2>>16)&0xff)<<16)
       | (MASKEDML_AES_SB((s3>>8)&0xff)<<8)   |  MASKEDML_AES_SB(s0&0xff);
    t2 = (MASKEDML_AES_SB((s2>>24)&0xff)<<24) | (MASKEDML_AES_SB((s3>>16)&0xff)<<16)
       | (MASKEDML_AES_SB((s0>>8)&0xff)<<8)   |  MASKEDML_AES_SB(s1&0xff);
    t3 = (MASKEDML_AES_SB((s3>>24)&0xff)<<24) | (MASKEDML_AES_SB((s0>>16)&0xff)<<16)
       | (MASKEDML_AES_SB((s1>>8)&0xff)<<8)   |  MASKEDML_AES_SB(s2&0xff);
    #undef MASKEDML_AES_SB
    *lo = ((u64)(t0 ^ k[0]) << 32) | (u64)(t1 ^ k[1]);
    *hi = ((u64)(t2 ^ k[2]) << 32) | (u64)(t3 ^ k[3]);
}

extern __shared__ u32 maskedml_aes_sT[];

// The expanded key
static __device__ __constant__ u32 AES_ROOT_RK[44];

__device__ __forceinline__ void aes_load_ttable_shared() {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        maskedml_aes_sT[i] = AES_T0[i];
        maskedml_aes_sT[AES_T_STRIDE + i]      = AES_T1[i];
        maskedml_aes_sT[2 * AES_T_STRIDE + i]  = AES_T2[i];
        maskedml_aes_sT[3 * AES_T_STRIDE + i]  = AES_T3[i];
    }
}

template <bool, bool> struct AesStreamT {
    u64 nonce, index;
    u32 ordinal;
    u64 w[2];
    int have;
    unsigned int boxmuller_flag;
};

typedef AesStreamT<false, false> AesStream;

__device__ __forceinline__ const u32* aes_stream_table(const AesStream*) {
    return maskedml_aes_sT;
}

__device__ __forceinline__ void aes_stream_refill(AesStream* s) {
    aes_ctr_u128(AES_ROOT_RK, aes_stream_table(s),
                 (u32)(s->nonce >> 32), (u32)s->nonce,
                 (u32)((s->ordinal << 16) | (u32)(s->index >> 32)),
                 (u32)s->index, &s->w[0], &s->w[1]);
    ++s->ordinal;
    s->have = 4;
}

__device__ __forceinline__ u32 curand(AesStream* s) {
    if (s->have == 0) aes_stream_refill(s);
    const int i = 4 - s->have;
    --s->have;
    const u32 v = (i < 2) ? (u32)(s->w[0] >> (32 * (1 - i)))
                          : (u32)(s->w[1] >> (32 * (3 - i)));
    return s->boxmuller_flag ? 0u : v;
}

__device__ __forceinline__ u64 random_u64(AesStream* s) {
    return ((u64)curand(s) << 32) | (u64)curand(s);
}

__device__ __forceinline__ void aes_stream_init(AesStream* s, u64 nonce,
                                                u64 index, u32 base) {
    s->nonce = nonce & ~MML_MASK_ZERO_BIT;
    s->index = index;
    s->ordinal = base; s->have = 0;
    s->boxmuller_flag = (nonce & MML_MASK_ZERO_BIT) ? 1 : 0;
}

}  // namespace maskedml_aes
