// Truncation of the lower triangle of QK^T (H100)
#include <cuda_runtime.h>
#include <cstdint>

#include "llm_sw_common.cuh"
#include "trunc_ts.cuh"
#include "aes_root.cuh"
#include "mask_stream.cuh"

namespace llmsw {
void llmsw_set_root_attn_opt(const unsigned int* rk) {
  MASKEDML_AES_ROOT_INSTALL(rk);
}

struct FastDiv64 {
  long long d;
  unsigned long long mul;
  int sh;
};

static inline FastDiv64 make_fast_div64(long long d) {
  FastDiv64 fd;
  if (d <= 1) {
    fd.d = 1; fd.mul = 0ULL; fd.sh = 0;
    return fd;
  }
  fd.d = d;
  const unsigned long long ud = static_cast<unsigned long long>(d);
  if ((ud & (ud - 1ULL)) == 0ULL) {
    fd.mul = 0ULL;
    fd.sh = __builtin_ctzll(ud);
    return fd;
  }
  const int l = 63 - __builtin_clzll(ud);
  const unsigned __int128 num = (static_cast<unsigned __int128>(1) << (64 + l));
  fd.mul = static_cast<unsigned long long>((num + static_cast<unsigned __int128>(ud) - 1) / static_cast<unsigned __int128>(ud));
  fd.sh = l;
  return fd;
}

__device__ __forceinline__ long long fast_div64(long long n, const FastDiv64& fd) {
  if (fd.mul == 0ULL) return static_cast<long long>(static_cast<unsigned long long>(n) >> fd.sh);
  return static_cast<long long>(__umul64hi(static_cast<unsigned long long>(n), fd.mul) >> fd.sh);
}

__device__ __forceinline__ void fast_divmod64(
    long long n, const FastDiv64& fd, long long& q, long long& r) {
  if (fd.mul == 0ULL) {
    q = static_cast<long long>(static_cast<unsigned long long>(n) >> fd.sh);
    r = n & (fd.d - 1LL);
  } else {
    q = static_cast<long long>(__umul64hi(static_cast<unsigned long long>(n), fd.mul) >> fd.sh);
    r = n - q * fd.d;
  }
}

__device__ __forceinline__ u64 attn_resolve_seed(
    u64 host_seed, const int64_t* device_seeds, long long seed_offset) {
  return device_seeds ? static_cast<u64>(device_seeds[seed_offset]) : host_seed;
}

template <class RNG> struct causal_ts_group {
  static const int value = mask_block_words<RNG>::value == 16 ? 8 : 4;
};

template <class RNG, bool FUSED_SENTINEL, int GRP>
__global__ void __launch_bounds__(256, 4)
llmsw_ts_pub_causal_g4_kernel(
    const int64_t* __restrict__ x,
    int64_t* __restrict__ out,
    const int64_t* __restrict__ starts,
    long long half, FastDiv64 fd_G, FastDiv64 fd_M, FastDiv64 fd_ng,
    int M, int N,
    int k, u64 seed, long long cmul, int k2, u64 /*seed2*/,
    const int64_t* __restrict__ device_seeds, long long seed_offset,
    int64_t sentinel, bool skip_dead_store) {
  static_assert(GRP == 4 || GRP == 8, "columns per thread");
  MaskBlock<RNG> mblk;
  const long long n_groups = half / GRP;
  const long long gidx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (gidx >= n_groups) return;

  const long long e0 = gidx * GRP;
  long long q, colg, entry, row_ll;
  fast_divmod64(gidx, fd_ng, q, colg);
  const int col0 = static_cast<int>(colg) * GRP;
  fast_divmod64(q, fd_M, entry, row_ll);
  const int row = static_cast<int>(row_ll);

  const long long eye = static_cast<long long>(N - M) + row;
  long long lo = 0;
  if (starts != nullptr) {
    lo = starts[fast_div64(entry, fd_G)];
    if (lo < 0) lo = 0;
    if (lo > eye) lo = eye;
  }

  if (static_cast<long long>(col0) > eye || static_cast<long long>(col0 + GRP - 1) < lo) {
    if (!skip_dead_store) {
      #pragma unroll
      for (int p = 0; p < GRP; p += 2)
        *reinterpret_cast<longlong2*>(out + e0 + p) = make_longlong2(0LL, 0LL);
      #pragma unroll
      for (int p = 0; p < GRP; p += 2)
        *reinterpret_cast<longlong2*>(out + half + e0 + p) = make_longlong2(sentinel, sentinel);
    }
    return;
  }

  u64 v0[GRP], v1[GRP];
  #pragma unroll
  for (int p = 0; p < GRP; p += 2) {
    const longlong2 a = *reinterpret_cast<const longlong2*>(x + e0 + p);
    v0[p] = static_cast<u64>(a.x);
    v0[p + 1] = static_cast<u64>(a.y);
  }
  #pragma unroll
  for (int p = 0; p < GRP; p += 2) {
    const longlong2 a = *reinterpret_cast<const longlong2*>(x + half + e0 + p);
    v1[p] = static_cast<u64>(a.x);
    v1[p + 1] = static_cast<u64>(a.y);
  }

  seed = attn_resolve_seed(seed, device_seeds, seed_offset);
  RNG st;
  mask_init(&st, mblk, seed, static_cast<u64>(gidx), 0);
  #pragma unroll
  for (int qv = 0; qv < GRP; ++qv) {
    u64 q0, q1;
    ts::ts1_biased_st(&st, v0[qv], v1[qv], k, &q0, &q1);
    v0[qv] = q0;
    v1[qv] = q1;
  }

  if (cmul != 0) {
    #pragma unroll
    for (int qv = 0; qv < GRP; ++qv) {
      v0[qv] *= static_cast<u64>(cmul);
      v1[qv] *= static_cast<u64>(cmul);
    }
    if (k2 > 0) {
      #pragma unroll
      for (int qv = 0; qv < GRP; ++qv) {
        u64 o0, o1;
        ts::ts1_biased_st(&st, v0[qv], v1[qv], k2, &o0, &o1);
        v0[qv] = o0;
        v1[qv] = o1;
      }
    }
  }

  // Groups that cross the diagonal
  if (static_cast<long long>(col0 + GRP - 1) > eye || static_cast<long long>(col0) < lo) {
    #pragma unroll
    for (int qv = 0; qv < GRP; ++qv) {
      const long long c = static_cast<long long>(col0 + qv);
      if (c > eye || c < lo) {
        v0[qv] = 0ULL;
        v1[qv] = static_cast<u64>(sentinel);
      }
    }
  }

  #pragma unroll
  for (int p = 0; p < GRP; p += 2)
    *reinterpret_cast<longlong2*>(out + e0 + p) =
        make_longlong2(static_cast<int64_t>(v0[p]), static_cast<int64_t>(v0[p + 1]));
  #pragma unroll
  for (int p = 0; p < GRP; p += 2)
    *reinterpret_cast<longlong2*>(out + half + e0 + p) =
        make_longlong2(static_cast<int64_t>(v1[p]), static_cast<int64_t>(v1[p + 1]));
}

template <class RNG, int GRP>
static void causal_grouped_launch_n(
    const int64_t* x, int64_t* out, const int64_t* starts,
    long long half, const FastDiv64& fd_G, const FastDiv64& fd_M, int M, int N,
    int k, u64 seed, long long cmul, int k2, u64 seed2,
    const int64_t* device_seeds, long long seed_offset,
    int64_t sentinel, bool skip_dead_store, cudaStream_t stream) {
  const long long blocks = (half / GRP + 255) / 256;
  llmsw_ts_pub_causal_g4_kernel<RNG, true, GRP>
      <<<static_cast<unsigned int>(blocks), 256,
         mask_smem<RNG>::words * sizeof(unsigned int), stream>>>(
          x, out, starts, half, fd_G, fd_M, make_fast_div64(N / GRP), M, N, k, seed, cmul, k2, seed2,
          device_seeds, seed_offset, sentinel, skip_dead_store);
}

// Two truncations per output
template <class RNG>
static void causal_grouped_launch(
    const int64_t* x, int64_t* out, const int64_t* starts,
    long long half, const FastDiv64& fd_G, const FastDiv64& fd_M, int M, int N,
    int k, u64 seed, long long cmul, int k2, u64 seed2,
    const int64_t* device_seeds, long long seed_offset,
    int64_t sentinel, bool skip_dead_store, cudaStream_t stream) {
  if constexpr (causal_ts_group<RNG>::value != 4) {
    if (cmul != 0 && k2 > 0) {
      causal_grouped_launch_n<RNG, causal_ts_group<RNG>::value>(
          x, out, starts, half, fd_G, fd_M, M, N, k, seed, cmul, k2, seed2,
          device_seeds, seed_offset, sentinel, skip_dead_store, stream);
      return;
    }
  }
  causal_grouped_launch_n<RNG, 4>(x, out, starts, half, fd_G, fd_M, M, N, k, seed, cmul, k2, seed2,
                                  device_seeds, seed_offset, sentinel, skip_dead_store, stream);
}

int llmsw_ts_pub_causal_launch(
    const int64_t* x, int64_t* out, const int64_t* starts,
    long long half, int G, int M, int N,
    int k, u64 seed, long long cmul, int k2, u64 seed2,
    const int64_t* device_seeds, long long seed_offset,
    int64_t sentinel, int mode, cudaStream_t stream) {
  if (!x || !out || half <= 0 || k < 1 || k > 62 || M <= 0 || N < M || G <= 0) return -1;
  if ((half % (static_cast<long long>(M) * N)) != 0) return -1;
  if (mode != 2 || (N & 7) != 0 || (half & 7) != 0 || k > ts::TS1_MAX_K ||
      (cmul != 0 && k2 > ts::TS1_MAX_K)) return -1;
  const bool skip_dead_store = out == x;
  const FastDiv64 fd_G = make_fast_div64(G);
  const FastDiv64 fd_M = make_fast_div64(M);
  MASKEDML_MASK_DISPATCH((
      causal_grouped_launch<RNGSEL>(
          x, out, starts, half, fd_G, fd_M, M, N, k, seed, cmul, k2, seed2,
          device_seeds, seed_offset, sentinel, skip_dead_store, stream)));
  return static_cast<int>(cudaGetLastError());
}

}  // namespace llmsw
