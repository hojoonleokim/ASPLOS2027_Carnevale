// Split of shares into signed 8-bit limbs, and integer GEMM
#include "mask_stream.cuh"
#include <cstdint>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_types.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/gemm/device/gemm_batched.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>

#include <iostream>
#include <stdexcept>

#include "gemm_int.h"

#include <c10/cuda/CUDAStream.h>

#include "aes_root.cuh"

template <typename TB, typename W, int Stages>
using CutlassBatchedGemmRRR_Sm80 = cutlass::gemm::device::GemmBatched<int64_t,
                                                cutlass::layout::RowMajor,
                                                int64_t,
                                                cutlass::layout::RowMajor,
                                                int64_t,
                                                cutlass::layout::RowMajor,
                                                int64_t,
                                                cutlass::arch::OpClassSimt,
                                                cutlass::arch::Sm80,
                                                TB, W, cutlass::gemm::GemmShape<1, 1, 1>,
                                                cutlass::epilogue::thread::LinearCombination<int64_t, 1, int64_t, int64_t>,
                                                cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,
                                                Stages, 1, 1>;

template <typename Gemm>
cutlass::Status RunTunedBatchedGemm64(
    int M, int K, int N, int64_t alpha,
    int64_t const *A, int lda, int64_t const *B, int ldb,
    int64_t beta, int64_t *C, int ldc,
    long long batch_stride_A, long long batch_stride_B, long long batch_stride_C, int batch_count,
    cudaStream_t stream) {
  Gemm gemm_operator;
  typename Gemm::Arguments args({M, N, K},
                               {A, lda}, batch_stride_A,
                               {B, ldb}, batch_stride_B,
                               {C, ldc}, batch_stride_C,
                               {C, ldc}, batch_stride_C,
                               {alpha, beta}, batch_count);
  cutlass::Status status = gemm_operator.can_implement(args);
  if (status != cutlass::Status::kSuccess) return status;
  return gemm_operator(args, nullptr, stream);
}

template <typename T, int Count>
class GemmTruncDiv {
public:
  using ElementOutput = T;
  using ElementSource = T;
  using ElementAccumulator = T;
  using ElementCompute = T;
  using ElementC = T;
  using ElementD = T;
  static int const kCount = Count;
  using FragmentOutput = cutlass::Array<T, kCount>;
  using FragmentSource = cutlass::Array<T, kCount>;
  using FragmentAccumulator = cutlass::Array<T, kCount>;

  struct Params {
    int log2_div;
    CUTLASS_HOST_DEVICE Params() : log2_div(0) {}
    CUTLASS_HOST_DEVICE Params(int log2_div_) : log2_div(log2_div_) {}
  };

private:
  int log2_div_;

public:
  CUTLASS_HOST_DEVICE GemmTruncDiv(Params const &params) : log2_div_(params.log2_div) {}
  CUTLASS_HOST_DEVICE bool is_source_needed() const { return false; }
  CUTLASS_HOST_DEVICE void set_k_partition(int k_partition, int k_partition_count) {}

  CUTLASS_HOST_DEVICE FragmentOutput operator()(FragmentAccumulator const &accumulator) const {
    FragmentOutput out;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kCount; ++i) {
      T v = accumulator[i];
      out[i] = v;
    }
    return out;
  }
  CUTLASS_HOST_DEVICE FragmentOutput operator()(FragmentAccumulator const &accumulator,
                                                FragmentSource const &) const {
    return (*this)(accumulator);
  }
};

template <typename TB, typename W, int Stages, typename Op>
using CutlassGemmRRR_Sm80_Ep = cutlass::gemm::device::Gemm<int64_t,
                                                cutlass::layout::RowMajor,
                                                int64_t,
                                                cutlass::layout::RowMajor,
                                                int64_t,
                                                cutlass::layout::RowMajor,
                                                int64_t,
                                                cutlass::arch::OpClassSimt,
                                                cutlass::arch::Sm80,
                                                TB, W, cutlass::gemm::GemmShape<1, 1, 1>,
                                                Op,
                                                cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
                                                Stages, 1, 1>;

template <typename TB, typename W, int Stages, typename Op>
using CutlassGemmRCR_Sm80_Ep = cutlass::gemm::device::Gemm<int64_t,
                                                cutlass::layout::RowMajor,
                                                int64_t,
                                                cutlass::layout::ColumnMajor,
                                                int64_t,
                                                cutlass::layout::RowMajor,
                                                int64_t,
                                                cutlass::arch::OpClassSimt,
                                                cutlass::arch::Sm80,
                                                TB, W, cutlass::gemm::GemmShape<1, 1, 1>,
                                                Op,
                                                cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
                                                Stages, 1, 1>;

template <typename Gemm>
cutlass::Status RunGemmEp(
    int M, int K, int N,
    int64_t const *A, int lda, int64_t const *B, int ldb,
    int64_t const *Csrc, int ldc_src, int64_t *D, int ldc,
    typename Gemm::EpilogueOutputOp::Params const &ep, cudaStream_t stream) {
  Gemm gemm_operator;
  typename Gemm::Arguments args({M, N, K}, {A, lda}, {B, ldb}, {Csrc, ldc_src}, {D, ldc}, ep);
  cutlass::Status status = gemm_operator.can_implement(args);
  if (status != cutlass::Status::kSuccess) return status;
  return gemm_operator(args, nullptr, stream);
}

bool cutlass_gemm64(int64_t *A, int64_t *B, int64_t *C,
                    int M, int K, int N, bool isRowMajor) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    int lda = K;
    int ldb = isRowMajor ? N : K;
    int ldc = N;
    typedef cutlass::gemm::GemmShape<64, 32, 8>  TB;
    typedef cutlass::gemm::GemmShape<32, 32, 8>  Warp32;
    typedef GemmTruncDiv<int64_t, 1> TruncOp;
    TruncOp::Params ep(0);
    cutlass::Status st;
    if (isRowMajor)
        st = RunGemmEp<CutlassGemmRRR_Sm80_Ep<TB, Warp32, 3, TruncOp>>(M, K, N, A, lda, B, ldb, C, ldc, C, ldc, ep, stream);
    else
        st = RunGemmEp<CutlassGemmRCR_Sm80_Ep<TB, Warp32, 3, TruncOp>>(M, K, N, A, lda, B, ldb, C, ldc, C, ldc, ep, stream);
    if (st != cutlass::Status::kSuccess) return false;
    cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess) {
        std::cerr << "CUTLASS GEMM kernel failed: "
          << cudaGetErrorString(result) << std::endl;
        return false;
    }
    return true;
}

void cutlass_gemm64_strided(int64_t *A, int64_t *B, int64_t *C, int M, int K, int N,
                            int lda, int ldb, int ldc,
                            long long bsA, long long bsB, long long bsC, int batch) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    int64_t alpha = 1;
    int64_t beta = 0;

    typedef cutlass::gemm::GemmShape<64, 64, 8>  Batched_TB;
    typedef cutlass::gemm::GemmShape<32, 32, 8>  BatchedSmallN_TB;
    typedef cutlass::gemm::GemmShape<32, 32, 8>  Warp32;
    cutlass::Status st = cutlass::Status::kErrorNotSupported;

    if (N <= 32)
        st = RunTunedBatchedGemm64<CutlassBatchedGemmRRR_Sm80<BatchedSmallN_TB, Warp32, 3>>(
                 M, K, N, alpha, A, lda, B, ldb, beta, C, ldc, bsA, bsB, bsC, batch, stream);
    else
        st = RunTunedBatchedGemm64<CutlassBatchedGemmRRR_Sm80<Batched_TB, Warp32, 3>>(
                 M, K, N, alpha, A, lda, B, ldb, beta, C, ldc, bsA, bsB, bsC, batch, stream);
    if (st != cutlass::Status::kSuccess)
        throw std::runtime_error("matmul64_strided: CUTLASS cannot run this shape");

    cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess) {
        std::cerr << "CUTLASS strided GEMM kernel failed: "
          << cudaGetErrorString(result) << std::endl;
    }
}

__global__ void int8limb_decompose_kernel(
    const int64_t *__restrict__ x, int8_t *__restrict__ out, long flat, int NL) {
    long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= flat) return;
    unsigned long long v = (unsigned long long)x[t];
    for (int i = 0; i < NL; ++i)
        out[(long)i * flat + t] = (int8_t)((int)((v >> (8 * i)) & 0xFFu) - 128);
}

__device__ __forceinline__ void store_decomposed8_u4(
    const uint4 &v0, const uint4 &v1, const uint4 &v2, const uint4 &v3,
    int8_t *__restrict__ out, long flat, long t8, int NL) {
    auto emit4 = [&](unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                     unsigned b0, unsigned b1, unsigned b2, unsigned b3,
                     int plane_base) {
        const unsigned t01_lo = __byte_perm(a0, a1, 0x5140);
        const unsigned t23_lo = __byte_perm(a2, a3, 0x5140);
        const unsigned u01_lo = __byte_perm(b0, b1, 0x5140);
        const unsigned u23_lo = __byte_perm(b2, b3, 0x5140);
        if (plane_base + 0 < NL) {
            const unsigned lo = __byte_perm(t01_lo, t23_lo, 0x5410) ^ 0x80808080u;
            const unsigned hi = __byte_perm(u01_lo, u23_lo, 0x5410) ^ 0x80808080u;
            *reinterpret_cast<uint2 *>(out + (long)(plane_base + 0) * flat + t8) = make_uint2(lo, hi);
        }
        if (plane_base + 1 < NL) {
            const unsigned lo = __byte_perm(t01_lo, t23_lo, 0x7632) ^ 0x80808080u;
            const unsigned hi = __byte_perm(u01_lo, u23_lo, 0x7632) ^ 0x80808080u;
            *reinterpret_cast<uint2 *>(out + (long)(plane_base + 1) * flat + t8) = make_uint2(lo, hi);
        }
        if (plane_base + 2 < NL) {
            const unsigned t01_hi = __byte_perm(a0, a1, 0x7362);
            const unsigned t23_hi = __byte_perm(a2, a3, 0x7362);
            const unsigned u01_hi = __byte_perm(b0, b1, 0x7362);
            const unsigned u23_hi = __byte_perm(b2, b3, 0x7362);
            const unsigned lo2 = __byte_perm(t01_hi, t23_hi, 0x5410) ^ 0x80808080u;
            const unsigned hi2 = __byte_perm(u01_hi, u23_hi, 0x5410) ^ 0x80808080u;
            *reinterpret_cast<uint2 *>(out + (long)(plane_base + 2) * flat + t8) = make_uint2(lo2, hi2);
            if (plane_base + 3 < NL) {
                const unsigned lo3 = __byte_perm(t01_hi, t23_hi, 0x7632) ^ 0x80808080u;
                const unsigned hi3 = __byte_perm(u01_hi, u23_hi, 0x7632) ^ 0x80808080u;
                *reinterpret_cast<uint2 *>(out + (long)(plane_base + 3) * flat + t8) = make_uint2(lo3, hi3);
            }
        }
    };
    emit4(v0.x, v0.z, v1.x, v1.z, v2.x, v2.z, v3.x, v3.z, 0);
    if (NL > 4) {
        emit4(v0.y, v0.w, v1.y, v1.w, v2.y, v2.w, v3.y, v3.w, 4);
    }
}

// Eight elements per thread
__global__ void __launch_bounds__(256)
int8limb_decompose8_kernel(
    const int64_t *__restrict__ x, int8_t *__restrict__ out, long flat, int NL) {
    __shared__ uint4 smem[8][128];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long w_base = ((long)blockIdx.x * blockDim.x + (threadIdx.x & ~31)) * 8;
    const long t8 = w_base + (long)lane * 8;
    if (w_base >= flat) return;

    uint4 v0, v1, v2, v3;
    if (w_base + 256 <= flat && (((uintptr_t)x) & 15) == 0) {
        const uint4 *src_u4 = reinterpret_cast<const uint4 *>(x + w_base);
        uint4 *wsm = smem[warp];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int idx = (q << 5) + lane;
            const int g = idx >> 2;
            const int s = idx & 3;
            wsm[(g << 2) | (s ^ ((g >> 1) & 3))] = src_u4[idx];
        }
        __syncwarp();
        const int sw = (lane >> 1) & 3;
        const int l4 = lane << 2;
        v0 = wsm[l4 | (0 ^ sw)];
        v1 = wsm[l4 | (1 ^ sw)];
        v2 = wsm[l4 | (2 ^ sw)];
        v3 = wsm[l4 | (3 ^ sw)];
    } else {
        if (t8 >= flat) return;
        const unsigned long long *xp = reinterpret_cast<const unsigned long long *>(x + t8);
        const unsigned long long e0 = xp[0], e1 = xp[1], e2 = xp[2], e3 = xp[3];
        const unsigned long long e4 = xp[4], e5 = xp[5], e6 = xp[6], e7 = xp[7];
        v0 = make_uint4((unsigned)e0, (unsigned)(e0 >> 32), (unsigned)e1, (unsigned)(e1 >> 32));
        v1 = make_uint4((unsigned)e2, (unsigned)(e2 >> 32), (unsigned)e3, (unsigned)(e3 >> 32));
        v2 = make_uint4((unsigned)e4, (unsigned)(e4 >> 32), (unsigned)e5, (unsigned)(e5 >> 32));
        v3 = make_uint4((unsigned)e6, (unsigned)(e6 >> 32), (unsigned)e7, (unsigned)(e7 >> 32));
    }
    store_decomposed8_u4(v0, v1, v2, v3, out, flat, t8, NL);
}

__global__ void int8limb_decompose_perm_kernel(
    const int64_t *__restrict__ x, int8_t *__restrict__ out, long flat, int NL,
    long K, long Mhalf) {
    long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= flat) return;
    const long r = t / K, k = t - r * K;
    const long g = (r >> 4) * 8 + (r & 7) + (((r >> 3) & 1) ? Mhalf : 0);
    unsigned long long v = (unsigned long long)x[g * K + k];
    for (int i = 0; i < NL; ++i)
        out[(long)i * flat + t] = (int8_t)((int)((v >> (8 * i)) & 0xFFu) - 128);
}

// Limbs of eight elements side by side
__global__ void __launch_bounds__(256)
int8limb_decompose_perm8_kernel(
    const int64_t *__restrict__ x, int8_t *__restrict__ out, long flat, int NL,
    long K, long Mhalf) {
    __shared__ uint4 smem[8][128];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long w_base = ((long)blockIdx.x * blockDim.x + (threadIdx.x & ~31)) * 8;
    const long t8 = w_base + (long)lane * 8;
    if (w_base >= flat) return;

    const long wr = w_base / K;
    const long wk = w_base - wr * K;
    uint4 v0, v1, v2, v3;
    if (w_base + 256 <= flat && wk + 256 <= K && (((uintptr_t)x) & 15) == 0) {
        const long wg = (wr >> 4) * 8 + (wr & 7) + (((wr >> 3) & 1) ? Mhalf : 0);
        const uint4 *src_u4 = reinterpret_cast<const uint4 *>(x + wg * K + wk);
        uint4 *wsm = smem[warp];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int idx = (q << 5) + lane;
            const int g = idx >> 2;
            const int s = idx & 3;
            wsm[(g << 2) | (s ^ ((g >> 1) & 3))] = src_u4[idx];
        }
        __syncwarp();
        const int sw = (lane >> 1) & 3;
        const int l4 = lane << 2;
        v0 = wsm[l4 | (0 ^ sw)];
        v1 = wsm[l4 | (1 ^ sw)];
        v2 = wsm[l4 | (2 ^ sw)];
        v3 = wsm[l4 | (3 ^ sw)];
    } else {
        if (t8 >= flat) return;
        const long r = t8 / K, k = t8 - r * K;
        const long g = (r >> 4) * 8 + (r & 7) + (((r >> 3) & 1) ? Mhalf : 0);
        const unsigned long long *xp = reinterpret_cast<const unsigned long long *>(x + g * K + k);
        const unsigned long long e0 = xp[0], e1 = xp[1], e2 = xp[2], e3 = xp[3];
        const unsigned long long e4 = xp[4], e5 = xp[5], e6 = xp[6], e7 = xp[7];
        v0 = make_uint4((unsigned)e0, (unsigned)(e0 >> 32), (unsigned)e1, (unsigned)(e1 >> 32));
        v1 = make_uint4((unsigned)e2, (unsigned)(e2 >> 32), (unsigned)e3, (unsigned)(e3 >> 32));
        v2 = make_uint4((unsigned)e4, (unsigned)(e4 >> 32), (unsigned)e5, (unsigned)(e5 >> 32));
        v3 = make_uint4((unsigned)e6, (unsigned)(e6 >> 32), (unsigned)e7, (unsigned)(e7 >> 32));
    }
    store_decomposed8_u4(v0, v1, v2, v3, out, flat, t8, NL);
}

void int8limb_decompose_perm(int64_t *x, int8_t *out, long flat, int NL,
                             long K, long Mhalf) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    int threads = 256;
    long blocks = (flat + threads - 1) / threads;
    if (flat % 8 == 0 && K % 8 == 0 && ((uintptr_t)out & 7) == 0) {
        long blocks8 = (flat / 8 + threads - 1) / threads;
        int8limb_decompose_perm8_kernel<<<blocks8, threads, 0, stream>>>(
            x, out, flat, NL, K, Mhalf);
    } else int8limb_decompose_perm_kernel<<<blocks, threads, 0, stream>>>(
        x, out, flat, NL, K, Mhalf);
}

void int8limb_decompose(int64_t *x, int8_t *out, long flat, int NL) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    int threads = 256;
    long blocks = (flat + threads - 1) / threads;
    if (flat % 8 == 0 && ((uintptr_t)out & 7) == 0) {
        long blocks8 = (flat / 8 + threads - 1) / threads;
        int8limb_decompose8_kernel<<<blocks8, threads, 0, stream>>>(x, out, flat, NL);
    } else int8limb_decompose_kernel<<<blocks, threads, 0, stream>>>(x, out, flat, NL);
}

#include "gemm_s8limb_launch.h"

void s8_set_splitk_override(int v) {
    gemm_philox::s8_set_splitk_override(v);
    gemm_aes_4k::s8_set_splitk_override(v);
    gemm_chacha20::s8_set_splitk_override(v);
}

void cutlass_gemm_s8limb_exact(
    const int8_t* A, const int8_t* B, const int64_t* cconst, int64_t* C, int M,
    int K, int N, int NL, int LVLS, int log2_div, const int64_t* bias,
    int Mhalf, const int64_t* res, int akcat, int bkcat,
    unsigned long long ts1_seed, int* fused_out, int a_perm, const long long* ts1_seed_dev, long long ts1_seed_off) {
    switch (mask_rng_choice()) {
    case MASK_RNG_PHILOX:
        return gemm_philox::cutlass_gemm_s8limb_exact(
            A, B, cconst, C, M, K, N, NL, LVLS, log2_div, bias, Mhalf, res,
            akcat, bkcat, ts1_seed, fused_out, a_perm,
            ts1_seed_dev, ts1_seed_off);
    case MASK_RNG_CHACHA20:
        return gemm_chacha20::cutlass_gemm_s8limb_exact(
            A, B, cconst, C, M, K, N, NL, LVLS, log2_div, bias, Mhalf, res,
            akcat, bkcat, ts1_seed, fused_out, a_perm,
            ts1_seed_dev, ts1_seed_off);
    default:
        return gemm_aes_4k::cutlass_gemm_s8limb_exact(
            A, B, cconst, C, M, K, N, NL, LVLS, log2_div, bias, Mhalf, res,
            akcat, bkcat, ts1_seed, fused_out, a_perm,
            ts1_seed_dev, ts1_seed_off);
    }
}

bool cutlass_gemm_s8limb_exact_scatter(
    const int8_t* A, const int8_t* B, const int64_t* cconst, int64_t* C, int M,
    int K, int N, int NL, int LVLS, int log2_div, const int64_t* bias,
    int Mhalf, const int64_t* res, const int64_t* cmap, int n_valid,
    long long ldc, int akcat, int bkcat, unsigned long long ts1_seed,
    const long long* ts1_seed_dev, long long ts1_seed_off) {
    switch (mask_rng_choice()) {
    case MASK_RNG_PHILOX:
        return gemm_philox::cutlass_gemm_s8limb_exact_scatter(
            A, B, cconst, C, M, K, N, NL, LVLS, log2_div, bias, Mhalf, res,
            cmap, n_valid, ldc, akcat, bkcat, ts1_seed, ts1_seed_dev,
            ts1_seed_off);
    case MASK_RNG_CHACHA20:
        return gemm_chacha20::cutlass_gemm_s8limb_exact_scatter(
            A, B, cconst, C, M, K, N, NL, LVLS, log2_div, bias, Mhalf, res,
            cmap, n_valid, ldc, akcat, bkcat, ts1_seed, ts1_seed_dev,
            ts1_seed_off);
    default:
        return gemm_aes_4k::cutlass_gemm_s8limb_exact_scatter(
            A, B, cconst, C, M, K, N, NL, LVLS, log2_div, bias, Mhalf, res,
            cmap, n_valid, ldc, akcat, bkcat, ts1_seed, ts1_seed_dev,
            ts1_seed_off);
    }
}

void maskedml_aes_set_root(const unsigned int* rk) {
    MASKEDML_AES_ROOT_INSTALL(rk);
    gemm_philox::set_root(rk);
    gemm_aes_4k::set_root(rk);
    gemm_chacha20::set_root(rk);
}
