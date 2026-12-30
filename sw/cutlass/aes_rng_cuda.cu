// Random words in GPU memory
#include <cstdint>
#include <cuda_runtime.h>
#include "mask_stream.cuh"
#include "aes_root.cuh"

template <class RNG>
__global__ void mask_fill_kernel(int64_t* __restrict__ out, long long n,
                                 unsigned long long nonce, int bits,
                                 const int64_t* __restrict__ seedp,
                                 long long seed_idx) {
    MaskBlock<RNG> mblk;
    if (seedp != nullptr) nonce = (unsigned long long)seedp[seed_idx];
    const long long e0 = (blockIdx.x * (long long)blockDim.x + threadIdx.x) * 8;
    if (e0 >= n) return;
    RNG st;
    mask_init(&st, mblk, nonce, (unsigned long long)e0, 0);
    unsigned long long w[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = random_u64(&st);
    const unsigned long long mask =
        (bits >= 64) ? ~0ull : ((1ull << bits) - 1ull);
    if (e0 + 8 <= n && ((((uintptr_t)(out + e0)) & 31) == 0)) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) w[i] &= mask;
        ulonglong4* p = reinterpret_cast<ulonglong4*>(out + e0);
        p[0] = make_ulonglong4(w[0], w[1], w[2], w[3]);
        p[1] = make_ulonglong4(w[4], w[5], w[6], w[7]);
    } else {
        for (int i = 0; i < 8 && e0 + i < n; ++i)
            out[e0 + i] = (int64_t)(w[i] & mask);
    }
}

void aes_fill_launch(int64_t* out, long long n, unsigned long long nonce,
                     int bits, const int64_t* seedp, long long seed_idx,
                     cudaStream_t stream) {
    const long long groups = (n + 7) / 8;
    const int th = 256;
    const long long bl = (groups + th - 1) / th;
    MASKEDML_MASK_DISPATCH(MASKEDML_MASK_LAUNCH(
        mask_fill_kernel, RNGSEL, (unsigned int)bl, th, stream,
        out, n, nonce, bits, seedp, seed_idx));
}

MASKEDML_AES_ROOT_DEFINE
