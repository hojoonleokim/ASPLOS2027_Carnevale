// RMSNorm of one token
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdint>
#include "trunc_ts.cuh"
#include "aes_root.cuh"
#include "mask_stream.cuh"
#include "norm_short.cuh"

using namespace maskedml::pini;
typedef unsigned int u32;

namespace rms_nt_opt {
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

}  // namespace rms_nt_opt

namespace ns = norm_short;

template <class RNG>
__device__ __forceinline__ void rms_nt_square_single(
        const MaskBlock<RNG>& mblk, const int64_t* __restrict__ x, u64* __restrict__ x_sh0, u64* __restrict__ x_sh1,
        long long i, long long N, long long F, long long r, long long H, u64 seed_sq, u64* ss0, u64* ss1) {
    for (long long h = threadIdx.x; h < H; h += blockDim.x) {
        const long long f = r * H + h;
        const u64 x0 = (u64)x[i * F + f];
        const u64 x1 = (u64)x[(i + N) * F + f];
        if (x_sh0 != nullptr) { x_sh0[h] = x0; x_sh1[h] = x1; }
        RNG st;
        mask_init(&st, mblk, seed_sq, (u64)(i * F + f), 0);
        u64 c0, c1;
        pini_mul1(&st, x0, x1, x0, x1, &c0, &c1);
        *ss0 += c0; *ss1 += c1;          // sum modulo 2^64
    }
}

template <class SRC>
__device__ __forceinline__ void rms_nt_square(
        const SRC& src, const int64_t* __restrict__ p0, const int64_t* __restrict__ p1,
        u64* __restrict__ x_sh0, u64* __restrict__ x_sh1, long long H, u64* ss0, u64* ss1) {
    for (long long g = threadIdx.x; g * SRC::G < H; g += blockDim.x) {
        typename SRC::S st;
        src.at(&st, g);
#pragma unroll
        for (int j = 0; j < SRC::G; j += 2) {
            const long long h = g * SRC::G + j;
            u64 xa0, xb0, xa1, xb1, c0, c1;
            ns::pair_load(p0, h, H, &xa0, &xb0);
            ns::pair_load(p1, h, H, &xa1, &xb1);
            if (x_sh0 != nullptr && h < H) {
                *reinterpret_cast<ulonglong2*>(x_sh0 + h) = make_ulonglong2(xa0, xb0);
                *reinterpret_cast<ulonglong2*>(x_sh1 + h) = make_ulonglong2(xa1, xb1);
            }
            pini_mul1(&st, xa0, xa1, xa0, xa1, &c0, &c1);
            *ss0 += c0; *ss1 += c1;
            pini_mul1(&st, xb0, xb1, xb0, xb1, &c0, &c1);
            *ss0 += c0; *ss1 += c1;
        }
    }
}

template <class ST>
__device__ __forceinline__ void rms_nt_apply_one(ST* st, u64 x0, u64 x1, u64 rs0, u64 rs1, u64 wv, int log2S, u64* g0, u64* g1) {
    u64 c0, c1, ta0, ta1;
    pini_mul1(st, x0, x1, rs0, rs1, &c0, &c1);
    ts::ts1_biased_st(st, c0, c1, log2S, &ta0, &ta1);
    ts::ts1_biased_st(st, ta0 * wv, ta1 * wv, log2S, g0, g1);
}

template <class RNG>
__device__ __forceinline__ void rms_nt_apply_single(
        const MaskBlock<RNG>& mblk, const int64_t* __restrict__ x, const u64* __restrict__ x_sh0, const u64* __restrict__ x_sh1,
        const int64_t* __restrict__ w, int64_t* __restrict__ out, long long i, long long N, long long F, long long r, long long H,
        u64 rs0, u64 rs1, u64 seed_ap, int log2S) {
    for (long long h = threadIdx.x; h < H; h += blockDim.x) {
        const long long f = r * H + h;
        const u64 x0 = (x_sh0 != nullptr) ? x_sh0[h] : (u64)x[i * F + f];
        const u64 x1 = (x_sh1 != nullptr) ? x_sh1[h] : (u64)x[(i + N) * F + f];
        RNG st;
        mask_init(&st, mblk, seed_ap, (u64)(i * F + f), 0);
        u64 g0, g1;
        rms_nt_apply_one(&st, x0, x1, rs0, rs1, (u64)w[h], log2S, &g0, &g1);
        out[i * F + f] = (int64_t)g0;
        out[(i + N) * F + f] = (int64_t)g1;
    }
}

template <class SRC>
__device__ __forceinline__ void rms_nt_apply(
        const SRC& src, const int64_t* __restrict__ p0, const int64_t* __restrict__ p1,
        const u64* __restrict__ x_sh0, const u64* __restrict__ x_sh1, const int64_t* __restrict__ w,
        int64_t* __restrict__ o0, int64_t* __restrict__ o1, long long H, u64 rs0, u64 rs1, int log2S) {
    for (long long g = threadIdx.x; g * SRC::G < H; g += blockDim.x) {
        typename SRC::S st;
        src.at(&st, g);
#pragma unroll
        for (int j = 0; j < SRC::G; j += 2) {
            const long long h = g * SRC::G + j;
            u64 xa0, xb0, xa1, xb1, ga0, ga1, gb0, gb1;
            if (x_sh0 != nullptr) {
                const ulonglong2 v0 = *reinterpret_cast<const ulonglong2*>(x_sh0 + (h < H ? h : 0));
                const ulonglong2 v1 = *reinterpret_cast<const ulonglong2*>(x_sh1 + (h < H ? h : 0));
                xa0 = v0.x; xb0 = v0.y; xa1 = v1.x; xb1 = v1.y;
            } else {
                ns::pair_load(p0, h, H, &xa0, &xb0);
                ns::pair_load(p1, h, H, &xa1, &xb1);
            }
            const u64 wa = (h < H) ? (u64)w[h] : 0ULL, wb = (h + 1 < H) ? (u64)w[h + 1] : 0ULL;
            rms_nt_apply_one(&st, xa0, xa1, rs0, rs1, wa, log2S, &ga0, &ga1);
            rms_nt_apply_one(&st, xb0, xb1, rs0, rs1, wb, log2S, &gb0, &gb1);
            ns::pair_store(o0, h, H, ga0, gb0);
            ns::pair_store(o1, h, H, ga1, gb1);
        }
    }
}

template <int THREADS, class RNG, int MODE>
__device__ __forceinline__ void rms_nt_row(
        const MaskBlock<RNG>& mblk, u32* dyn, const int64_t* __restrict__ x, const int64_t* __restrict__ w,
        const int64_t* __restrict__ w_tab, int64_t* __restrict__ out, long long N, long long R, const rms_nt_opt::FastDiv64& fd_R,
        long long H, long long rho, u64 eps_sum, const ns::InvsqrtK& kc, u64 seed_sq, u64 s_a2b, u64 seed_ap, bool cache_x) {
    const long long F = R * H;
    long long i, r;
    rms_nt_opt::fast_divmod64(rho, fd_R, i, r);
    const int64_t* p0 = x + i * F + r * H;
    const int64_t* p1 = p0 + N * F;
    int64_t* o0 = out + i * F + r * H;
    int64_t* o1 = o0 + N * F;
    const int tid = threadIdx.x;
    constexpr bool HWF = mask_is_hwfifo<RNG>::value;
    typedef ns::RowPool<RNG> P;
    __shared__ __align__(16) u32 tape_w[ns::TAPE_WORDS];
    u32* const pool = dyn;
    u64* const x_sh0 = cache_x ? (u64*)(dyn + (MODE == ns::NS_POOL ? P::words(H) : 0LL)) : nullptr;
    u64* const x_sh1 = cache_x ? (x_sh0 + ((H + 1) & ~1LL)) : nullptr;

    __shared__ int64_t wt_sh[64];
    if (tid < 64) wt_sh[tid] = w_tab[tid];

    const int n_all = P::NT + (int)P::bs(H) + (int)P::ba(H);
    const int n_now = ns::pool_first_part<RNG>(H, THREADS);
    if constexpr (MODE == ns::NS_POOL) {
        ns::row_pool_fill<RNG>(pool, mblk, (u64)rho, H, s_a2b, seed_sq, seed_ap, 0, n_now, 0);
        __syncthreads();
    } else if constexpr (MODE == ns::NS_INPLACE && !HWF) {
        ns::row_tape_fill<RNG>(tape_w, mblk, (u64)rho, s_a2b);
    }
    u64 ss0 = 0, ss1 = 0;
    if constexpr (HWF) {
        rms_nt_square_single<RNG>(mblk, x, x_sh0, x_sh1, i, N, F, r, H, seed_sq, &ss0, &ss1);
    } else if constexpr (MODE == ns::NS_POOL) {
        rms_nt_square(ns::Pooled<RNG, 4>{pool + P::NT * P::BW}, p0, p1, x_sh0, x_sh1, H, &ss0, &ss1);
    } else {
        constexpr int G = ns::Inplace<RNG>::G;
        rms_nt_square(ns::Inplace<RNG>{mblk, seed_sq, (u64)(rho * ((H + G - 1) / G))}, p0, p1, x_sh0, x_sh1, H, &ss0, &ss1);
    }

    __shared__ u64 warp_red[2][THREADS / 32];
    u64 sum0 = 0, sum1 = 0;
    ns::block_sum<THREADS>(ss0, ss1, warp_red, &sum0, &sum1);

    __shared__ u64 rs_sh[2];
    if (tid < 32) {
        Share res;
        if constexpr (HWF)
            res = ns::invsqrt_warp(ns::InlineSrc<RNG>{mblk, s_a2b, (u64)rho}, sum0, sum1, wt_sh, eps_sum, kc);
        else
            res = ns::invsqrt_warp(ns::TapeSrc<RNG>{MODE == ns::NS_POOL ? pool : tape_w}, sum0, sum1, wt_sh, eps_sum, kc);
        if (tid == 0) { rs_sh[0] = res.s0; rs_sh[1] = res.s1; }
    } else if constexpr (MODE == ns::NS_POOL) {
        ns::row_pool_fill<RNG>(pool, mblk, (u64)rho, H, s_a2b, seed_sq, seed_ap, n_now, n_all, 32);
    }
    __syncthreads();
    const u64 rs0 = rs_sh[0], rs1 = rs_sh[1];

    if constexpr (HWF) {
        rms_nt_apply_single<RNG>(mblk, x, x_sh0, x_sh1, w, out, i, N, F, r, H, rs0, rs1, seed_ap, kc.log2S);
    } else if constexpr (MODE == ns::NS_POOL) {
        rms_nt_apply(ns::Pooled<RNG, 8>{pool + P::NT * P::BW}, p0, p1, x_sh0, x_sh1, w, o0, o1, H, rs0, rs1, kc.log2S);
    } else {
        constexpr int G = ns::Inplace<RNG>::G;
        rms_nt_apply(ns::Inplace<RNG>{mblk, seed_ap, (u64)(rho * ((H + G - 1) / G))}, p0, p1, x_sh0, x_sh1, w, o0, o1, H,
                           rs0, rs1, kc.log2S);
    }
}

template <int THREADS, class RNG, int MODE>
__global__ void __launch_bounds__(THREADS)
rmsnorm_nt_kernel(const int64_t* __restrict__ x, const int64_t* __restrict__ w, const int64_t* __restrict__ w_tab,
                  int64_t* __restrict__ out, long long N, long long R, rms_nt_opt::FastDiv64 fd_R, long long H, long long eps_sum,
                  long long KC, long long K3, long long K2, long long K1, long long K0, int log2S,
                  unsigned long long seed_sq, unsigned long long s_a2b, unsigned long long s_sor, unsigned long long s_brev,
                  unsigned long long s_bce, unsigned long long s_sep, unsigned long long s_a48, unsigned long long s_b48,
                  unsigned long long s_poly1, unsigned long long s_poly2, unsigned long long s_fin, unsigned long long s_a16,
                  unsigned long long s_b16, unsigned long long seed_ap,
                  const int64_t* __restrict__ device_seeds, long long seed_offset, bool cache_x) {
    MaskBlock<RNG> mblk;
    extern __shared__ __align__(16) unsigned int rms_dyn_smem[];
    if (device_seeds != nullptr) {
        seed_sq = (u64)device_seeds[seed_offset + 0];
        s_a2b = (u64)device_seeds[seed_offset + 1];
        seed_ap = (u64)device_seeds[seed_offset + 13];
    }
    (void)s_sor; (void)s_brev; (void)s_bce; (void)s_sep; (void)s_a48; (void)s_b48; (void)s_poly1; (void)s_poly2; (void)s_fin;
    (void)s_a16; (void)s_b16;
    rms_nt_row<THREADS, RNG, MODE>(mblk, rms_dyn_smem + mask_smem<RNG>::words, x, w, w_tab, out, N, R, fd_R, H, (long long)blockIdx.x,
                                   (u64)eps_sum, ns::InvsqrtK{KC, K3, K2, K1, K0, log2S}, seed_sq, s_a2b, seed_ap, cache_x);
}

void rmsnorm_nt_cuda_launch(const int64_t* x, const int64_t* w,
                            const int64_t* w_tab, int64_t* out,
                            long long N, long long R, long long H,
                            long long eps_sum, long long KC, long long K3,
                            long long K2, long long K1, long long K0,
                            int log2S,
                            const unsigned long long* seeds,
                            const int64_t* device_seeds, long long seed_offset,
                            cudaStream_t stream) {
    unsigned int blocks = (unsigned int)(N * R);
    if (blocks == 0) return;
    const size_t x_smem_bytes = (blocks == 1 && H >= 512 && H <= 8192)
        ? (size_t)2 * (size_t)((H + 1) & ~1LL) * sizeof(u64) : 0;
    ns::check_scale(log2S);
    const rms_nt_opt::FastDiv64 fd_R = rms_nt_opt::make_fast_div64(R);
    #define RMS_NT_GO(TPB, RNGT, MODE, POOL_BYTES)                                       \
        [&]() {                                                                          \
            const size_t own_ = mask_smem<RNGT>::words * sizeof(unsigned int) + (POOL_BYTES); \
            const bool cache_x = x_smem_bytes > 0 && own_ + x_smem_bytes + 8192 <= ns::optin_smem(); \
            const size_t sh_ = own_ + (cache_x ? x_smem_bytes : 0);                       \
            if (sh_ > 40 * 1024)                                                         \
                ns::smem_attr(rmsnorm_nt_kernel<TPB, RNGT, MODE>, sh_);   \
            rmsnorm_nt_kernel<TPB, RNGT, MODE><<<blocks, TPB, sh_, stream>>>(            \
                x, w, w_tab, out, N, R, fd_R, H, eps_sum, KC, K3, K2, K1, K0, log2S,     \
                seeds[0], seeds[1], seeds[2], seeds[3], seeds[4], seeds[5], seeds[6],    \
                seeds[7], seeds[8], seeds[9], seeds[10], seeds[11], seeds[12],           \
                seeds[13], device_seeds, seed_offset, cache_x);                          \
        }()
    #define RMS_NT_LAUNCH(TPB, RNGT)                                                     \
        [&](auto gen_) {                                                                 \
            typedef typename decltype(gen_)::type G_;                                    \
            if constexpr (ns::is_chacha<G_>::value) {                                    \
                ns::check_pool<G_>(H, 0);                                                \
                RMS_NT_GO(TPB, G_, ns::NS_POOL, (size_t)ns::RowPool<G_>::words(H) * 4);  \
            } else {                                                                     \
                RMS_NT_GO(TPB, G_, ns::NS_INPLACE, 0);                                   \
            }                                                                            \
        }(ns::Gen<RNGT>{})
    #define RMS_NT_DISPATCH(TPB) \
        MASKEDML_MASK_DISPATCH((RMS_NT_LAUNCH(TPB, RNGSEL)))
    if (blocks == 1 && H >= 512) { RMS_NT_DISPATCH(512); }
    else { RMS_NT_DISPATCH(256); }
    #undef RMS_NT_DISPATCH
    #undef RMS_NT_LAUNCH
    #undef RMS_NT_GO
}

struct RmsNt2Seeds {
  unsigned long long s[28];
};

// Two normalizations in one launch (Q and K)
template <int THREADS, class RNG, int MODE>
__global__ void __launch_bounds__(THREADS) rmsnorm_nt2_kernel(
    const int64_t *__restrict__ xa, const int64_t *__restrict__ wa,
    const int64_t *__restrict__ xb, const int64_t *__restrict__ wb,
    const int64_t *__restrict__ w_tab, int64_t *__restrict__ outa,
    int64_t *__restrict__ outb, long long Na, long long Ra,
    rms_nt_opt::FastDiv64 fd_Ra, long long Nb, long long Rb,
    rms_nt_opt::FastDiv64 fd_Rb, long long H, long long eps_sum, long long KC,
    long long K3, long long K2, long long K1, long long K0, int log2S,
    RmsNt2Seeds hs, const int64_t *__restrict__ device_seeds,
    long long seed_offset) {
  MaskBlock<RNG> mblk;
  extern __shared__ __align__(16) unsigned int rms_dyn_smem[];
  const long long rows_a = Na * Ra;
  const bool site_b = ((long long)blockIdx.x >= rows_a);
  const int sb = site_b ? 14 : 0;
  u64 seed_sq, s_a2b, seed_ap;
  if (device_seeds != nullptr) {
    seed_sq = (u64)device_seeds[seed_offset + sb + 0];
    s_a2b = (u64)device_seeds[seed_offset + sb + 1];
    seed_ap = (u64)device_seeds[seed_offset + sb + 13];
  } else {
    seed_sq = site_b ? hs.s[14] : hs.s[0];
    s_a2b = site_b ? hs.s[15] : hs.s[1];
    seed_ap = site_b ? hs.s[27] : hs.s[13];
  }
  const rms_nt_opt::FastDiv64 fd_R = site_b ? fd_Rb : fd_Ra;
  rms_nt_row<THREADS, RNG, MODE>(mblk, rms_dyn_smem + mask_smem<RNG>::words, site_b ? xb : xa, site_b ? wb : wa, w_tab,
                                 site_b ? outb : outa, site_b ? Nb : Na, site_b ? Rb : Ra, fd_R, H,
                                 (long long)blockIdx.x - (site_b ? rows_a : 0), (u64)eps_sum,
                                 ns::InvsqrtK{KC, K3, K2, K1, K0, log2S}, seed_sq, s_a2b, seed_ap, false);
}

void rmsnorm_nt2_cuda_launch(
    const int64_t *xa, const int64_t *wa, const int64_t *xb, const int64_t *wb,
    const int64_t *w_tab, int64_t *outa, int64_t *outb, long long Na,
    long long Ra, long long Nb, long long Rb, long long H, long long eps_sum,
    long long KC, long long K3, long long K2, long long K1, long long K0,
    int log2S, const unsigned long long *seeds, const int64_t *device_seeds,
    long long seed_offset, cudaStream_t stream) {
  unsigned int blocks = (unsigned int)(Na * Ra + Nb * Rb);
  if (blocks == 0)
    return;
  RmsNt2Seeds hs;
  for (int k = 0; k < 28; ++k)
    hs.s[k] = seeds[k];
  ns::check_scale(log2S);
  const rms_nt_opt::FastDiv64 fd_Ra = rms_nt_opt::make_fast_div64(Ra);
  const rms_nt_opt::FastDiv64 fd_Rb = rms_nt_opt::make_fast_div64(Rb);
#define RMS_NT2_GO(RNGT, MODE, POOL_BYTES)                                     \
  [&]() {                                                                      \
    const size_t sh_ = mask_smem<RNGT>::words * sizeof(unsigned int) + (POOL_BYTES); \
    if (sh_ > 40 * 1024)                                                       \
      ns::smem_attr(rmsnorm_nt2_kernel<256, RNGT, MODE>, sh_);                 \
    rmsnorm_nt2_kernel<256, RNGT, MODE><<<blocks, 256, sh_, stream>>>(         \
        xa, wa, xb, wb, w_tab, outa, outb, Na, Ra, fd_Ra, Nb, Rb, fd_Rb, H,    \
        eps_sum, KC, K3, K2, K1, K0, log2S, hs, device_seeds, seed_offset);    \
  }()
  MASKEDML_MASK_DISPATCH((
      [&](auto gen_) {
        typedef typename decltype(gen_)::type G_;
        if constexpr (ns::is_chacha<G_>::value) {
          ns::check_pool<G_>(H, 0);
          RMS_NT2_GO(G_, ns::NS_POOL, (size_t)ns::RowPool<G_>::words(H) * 4);
        } else {
          RMS_NT2_GO(G_, ns::NS_INPLACE, 0);
        }
      }(ns::Gen<RNGSEL>{})));
#undef RMS_NT2_GO
}

MASKEDML_AES_ROOT_DEFINE
