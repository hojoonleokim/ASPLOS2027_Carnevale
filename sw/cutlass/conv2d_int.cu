// Author: Neha Jawalkar
// Copyright:
//
// Copyright (c) 2024 Microsoft Research
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Modified by Kiwan Maeng for CrypTorch project.
#include <iostream>
#include <stdexcept>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_types.h>
#include <cutlass/conv/kernel/default_conv2d_fprop.h>
#include <cutlass/conv/device/implicit_gemm_convolution.h>
#include "conv2d_int.h"

#include <c10/cuda/CUDAStream.h>

namespace maskedml {
bool conv2d_direct_try(Conv2DParams const &p, const int64_t *d_I, const int64_t *d_F,
                       int64_t *d_C, cudaStream_t stream);
}

template <typename T, typename TBShape, typename WarpShape, int Stages,
          typename OutputOp = cutlass::epilogue::thread::LinearCombination<T, 1, T, T>>
using Conv2DFprop_Sm80 = typename cutlass::conv::kernel::DefaultConv2dFprop<
    T, cutlass::layout::TensorNHWC,
    T, cutlass::layout::TensorNHWC,
    T, cutlass::layout::TensorNHWC,
    T,
    cutlass::arch::OpClassSimt,
    cutlass::arch::Sm80,
    TBShape, WarpShape, cutlass::gemm::GemmShape<1, 1, 1>,
    OutputOp,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    Stages,
    cutlass::arch::OpMultiplyAdd,
    cutlass::conv::IteratorAlgorithm::kOptimized
>;

template <typename T, typename TBShape, typename WarpShape, int Stages,
          typename OutputOp = cutlass::epilogue::thread::LinearCombination<T, 1, T, T>>
using Conv2DImplicitGemm_Sm80 = cutlass::conv::device::ImplicitGemmConvolution<
    typename Conv2DFprop_Sm80<T, TBShape, WarpShape, Stages, OutputOp>::Kernel>;

template <typename ConvOp>
cutlass::Status RunTunedConv2d(Conv2DParams const &p, int64_t *d_I, int64_t *d_F,
                               int64_t *d_C, cudaStream_t stream,
                               typename ConvOp::EpilogueOutputOp::Params const &output_op =
                                   typename ConvOp::EpilogueOutputOp::Params()) {
    auto A = cutlass::TensorRef<int64_t, cutlass::layout::TensorNHWC>(
        d_I, cutlass::layout::TensorNHWC::packed({p.N, p.H, p.W, p.CI}));
    auto B = cutlass::TensorRef<int64_t, cutlass::layout::TensorNHWC>(
        d_F, cutlass::layout::TensorNHWC::packed({p.CO, p.FH, p.FW, p.CI}));
    auto C = cutlass::TensorRef<int64_t, cutlass::layout::TensorNHWC>(
        d_C, cutlass::layout::TensorNHWC::packed({p.N, p.OH, p.OW, p.CO}));
    cutlass::conv::Conv2dProblemSize problem_size(
        cutlass::Tensor4DCoord(p.N, p.H, p.W, p.CI),
        cutlass::Tensor4DCoord(p.CO, p.FH, p.FW, p.CI),
        cutlass::Tensor4DCoord(p.zPadHLeft, p.zPadHRight, p.zPadWLeft, p.zPadWRight),
        cutlass::MatrixCoord(p.strideH, p.strideW),
        cutlass::MatrixCoord(1, 1),
        cutlass::Tensor4DCoord(p.N, p.OH, p.OW, p.CO),
        cutlass::conv::Mode::kCrossCorrelation,
        1);
    typename ConvOp::Arguments arguments{problem_size, A, B, C, C, output_op};
    ConvOp op;
    cutlass::Status status = op.can_implement(arguments);
    if (status != cutlass::Status::kSuccess) return status;
    size_t workspace_size = op.get_workspace_size(arguments);
    uint8_t *workspace = nullptr;
    if (workspace_size) cudaMallocAsync(&workspace, workspace_size, stream);
    status = op.initialize(arguments, workspace, stream);
    if (status == cutlass::Status::kSuccess) status = op(stream);
    if (workspace) cudaFreeAsync(workspace, stream);
    return status;
}

namespace maskedml {
template <
  typename Shape_,
  typename Count_,
  int Threads,
  int ElementsPerAccess,
  int ElementSize
>
struct OutputTileThreadMap16 {
  using Shape = Shape_;
  using Count = Count_;

  static int const kWarpSize = 32;
  static int const kThreads = Threads;
  static int const kWarpCount = kThreads / kWarpSize;

  static int const kElementsPerAccess = ElementsPerAccess;
  static int const kElementSize = ElementSize;

  struct Detail {
    static int const kIterationsCluster =
      ((Shape::kCluster > kWarpCount) ?
        Shape::kCluster / kWarpCount
        : 1);

    static int const kDeltaCluster =
      ((Shape::kCluster > kWarpCount) ?
        Shape::kRow * Count::kRow * Shape::kGroup * Count::kGroup * Shape::kCluster / kIterationsCluster
        : 1);

    static int const kCompactedDeltaCluster =
      ((Shape::kCluster > kWarpCount) ?
        Shape::kRow * Shape::kGroup * Shape::kCluster / kIterationsCluster
        : 1);

    static int const kWarpPartitionsCluster =
      ((Shape::kCluster > kWarpCount) ?
        kWarpCount
        : kWarpCount / Shape::kCluster);

    static int const kWarpsRemainingForGroups =
      ((Shape::kCluster > kWarpCount) ? 1 : kWarpCount / Shape::kCluster);

    static int const kIterationsGroup =
      ((Shape::kGroup > kWarpsRemainingForGroups) ?
        Shape::kGroup / kWarpsRemainingForGroups
        : 1);

    static int const kDeltaGroup =
      ((Shape::kGroup > kWarpsRemainingForGroups) ?
        Shape::kRow * Count::kRow * Shape::kGroup / kIterationsGroup
        : 1);

    static int const kCompactedDeltaGroup =
      ((Shape::kGroup > kWarpsRemainingForGroups) ?
        Shape::kRow * Shape::kGroup / kIterationsGroup
        : 1);

    static int const kWarpPartitionsGroup =
      ((Shape::kGroup > kWarpsRemainingForGroups) ?
        1
        : kWarpsRemainingForGroups / Shape::kGroup);

    static int const kWarpsRemainingForRows =
      ((Shape::kGroup > kWarpsRemainingForGroups) ?
        1
        : kWarpsRemainingForGroups / Shape::kGroup);

    using RowArrangement = cutlass::epilogue::threadblock::detail::RowArrangement<
      Shape,
      kWarpsRemainingForRows,
      kElementsPerAccess,
      kElementSize,
      true
    >;

    static int const kLaneHalves = (RowArrangement::kAccessWidth * RowArrangement::kAccessRows == 16) ? 2 : 1;
    static_assert(kLaneHalves == 1 || kIterationsGroup % 2 == 0,
                  "16-wide tile needs an even group-iteration count to split across half-warps");
    static int const kIterationsGroupSplit = kIterationsGroup / kLaneHalves;

    using WarpPartitions = cutlass::epilogue::threadblock::OutputTileShape<
      RowArrangement::kWarpPartitionsColumn,
      RowArrangement::kWarpPartitionsRow,
      kWarpPartitionsGroup,
      kWarpPartitionsCluster,
      1>;

    static int const kAccessWidth = RowArrangement::kAccessWidth;
    static int const kAccessRows = RowArrangement::kAccessRows;
  };

  using Iterations = cutlass::epilogue::threadblock::OutputTileShape<
    Detail::RowArrangement::kIterationsColumn,
    Detail::RowArrangement::kIterationsRow,
    Detail::kIterationsGroupSplit,
    Detail::kIterationsCluster,
    1>;

  using Delta = cutlass::epilogue::threadblock::OutputTileShape<
    Detail::RowArrangement::kDeltaColumn,
    Detail::RowArrangement::kDeltaRow,
    Detail::kDeltaGroup,
    Detail::kDeltaCluster,
    1>;

  CUTLASS_HOST_DEVICE
  static cutlass::MatrixCoord initial_offset(int thread_idx) {
    int warp_idx = thread_idx / kWarpSize;
    int lane_idx = thread_idx % kWarpSize;

    int cluster_idx = warp_idx / Detail::WarpPartitions::kCluster;
    int residual_cluster = warp_idx % Detail::WarpPartitions::kCluster;

    int group_idx = residual_cluster / Detail::WarpPartitions::kGroup;
    int residual_group = residual_cluster % Detail::WarpPartitions::kGroup;

    int row_idx = residual_group / Detail::WarpPartitions::kRow;
    int col_idx = residual_group % Detail::WarpPartitions::kRow;

    int lane_half = lane_idx / Detail::kAccessWidth;
    int lane_col_offset = lane_idx % Detail::kAccessWidth;

    int cluster_offset = cluster_idx * Shape::kRow * Count::kRow * Shape::kGroup * Count::kGroup;
    int group_offset = group_idx * Shape::kRow * Count::kRow;
    int row_offset = row_idx * Iterations::kRow * Detail::kAccessRows;
    int column_offset = col_idx * Iterations::kColumn * Detail::kAccessWidth * kElementsPerAccess;

    return cutlass::MatrixCoord(
      cluster_offset + group_offset + row_offset
        + lane_half * Detail::kIterationsGroupSplit * Detail::kDeltaGroup,
      column_offset + lane_col_offset * kElementsPerAccess
    );
  }

  CUTLASS_HOST_DEVICE
  static cutlass::MatrixCoord iteration_offset(int iter_idx) {
    return cutlass::epilogue::threadblock::OutputTileThreadMapHelpers<Iterations, Delta>::iteration_offset(iter_idx);
  }

  struct CompactedThreadMap {
    using Shape = Shape_;

    using TileShape = cutlass::MatrixShape<
      Shape::kTile * Shape::kCluster * Shape::kGroup * Shape::kRow,
      Shape::kColumn
    >;

    using Iterations = cutlass::epilogue::threadblock::OutputTileShape<
      Detail::RowArrangement::kIterationsColumn,
      Detail::RowArrangement::kIterationsRow,
      Detail::kIterationsGroupSplit,
      Detail::kIterationsCluster,
      1>;

    using Delta = cutlass::epilogue::threadblock::OutputTileShape<
      Detail::RowArrangement::kDeltaColumn,
      Detail::RowArrangement::kDeltaRow,
      Detail::kCompactedDeltaGroup,
      Detail::kCompactedDeltaCluster,
      1>;

    static int const kElementsPerAccess = ElementsPerAccess;

    static int const kThreads = Threads;

    CUTLASS_HOST_DEVICE
    static cutlass::MatrixCoord initial_offset(int thread_idx) {
      int warp_idx = thread_idx / kWarpSize;
      int lane_idx = thread_idx % kWarpSize;

      int cluster_idx = warp_idx / Detail::WarpPartitions::kCluster;
      int residual_cluster = warp_idx % Detail::WarpPartitions::kCluster;

      int group_idx = residual_cluster / Detail::WarpPartitions::kGroup;
      int residual_group = residual_cluster % Detail::WarpPartitions::kGroup;

      int row_idx = residual_group / Detail::WarpPartitions::kRow;
      int col_idx = residual_group % Detail::WarpPartitions::kRow;

      int lane_half = lane_idx / Detail::kAccessWidth;
      int lane_col_offset = lane_idx % Detail::kAccessWidth;

      int cluster_offset = cluster_idx * Shape::kRow * Shape::kGroup;
      int group_offset = group_idx * Shape::kRow;
      int row_offset = row_idx * Iterations::kRow * Detail::kAccessRows;
      int column_offset = col_idx * Iterations::kColumn * Detail::kAccessWidth * kElementsPerAccess;

      cutlass::MatrixCoord coord(
        cluster_offset + group_offset + row_offset
          + lane_half * Detail::kIterationsGroupSplit * Detail::kCompactedDeltaGroup,
        column_offset + lane_col_offset * kElementsPerAccess
      );

      return coord;
    }
  };
};

template <
  typename Shape_,
  typename WarpMmaSimt_,
  typename OutputOp_,
  int ElementsPerAccess
>
struct EpilogueSimt16 {
  using Shape = Shape_;
  using WarpMmaSimt = WarpMmaSimt_;
  using OutputOp = OutputOp_;
  static int const kElementsPerAccess = ElementsPerAccess;
  static const int kPartitionsK = Shape::kK / WarpMmaSimt::Shape::kK;

  using ElementOutput = typename OutputOp::ElementOutput;
  using ElementAccumulator = typename WarpMmaSimt::ElementC;

  using WarpCount = cutlass::gemm::GemmShape<
    Shape::kM / WarpMmaSimt::Shape::kM,
    Shape::kN / WarpMmaSimt::Shape::kN,
    kPartitionsK
  >;

  static int const kGroupCount =
    WarpMmaSimt::Shape::kM / (WarpMmaSimt::Policy::WarpShape::kRow *
                              WarpMmaSimt::Policy::LaneMmaShape::kM);
  static int const kThreads = WarpCount::kCount * 32;
  static int const kIterations = WarpMmaSimt::Policy::LaneMmaShape::kM * kGroupCount;

  using OutputTileThreadMap = OutputTileThreadMap16<
    cutlass::epilogue::threadblock::OutputTileShape<
      Shape::kN, 1, WarpMmaSimt::Policy::WarpShape::kRow, WarpCount::kM, 1>,
    cutlass::epilogue::threadblock::OutputTileShape<
      1, WarpMmaSimt::Policy::LaneMmaShape::kM, kGroupCount, 1, kIterations>,
    kThreads,
    kElementsPerAccess,
    cutlass::sizeof_bits<ElementOutput>::value
  >;

  using OutputTileIterator = cutlass::epilogue::threadblock::PredicatedTileIterator<
    OutputTileThreadMap,
    ElementOutput
  >;

  using AccumulatorFragmentIterator = cutlass::epilogue::warp::FragmentIteratorSimt<
    typename WarpMmaSimt::Shape,
    typename WarpMmaSimt::ThreadMma,
    cutlass::layout::RowMajor,
    typename WarpMmaSimt::Policy
  >;

  using WarpTileIterator = cutlass::epilogue::warp::TileIteratorSimt<
    typename WarpMmaSimt::Shape,
    typename WarpMmaSimt::ThreadMma,
    ElementAccumulator,
    cutlass::layout::RowMajor,
    typename WarpMmaSimt::Policy
  >;

  using SharedLoadIterator = cutlass::epilogue::threadblock::SharedLoadIterator<
    typename OutputTileThreadMap::CompactedThreadMap,
    ElementAccumulator
  >;

  using Padding = typename WarpTileIterator::Padding;

  using Epilogue = cutlass::epilogue::threadblock::Epilogue<
    Shape,
    WarpMmaSimt,
    kPartitionsK,
    OutputTileIterator,
    AccumulatorFragmentIterator,
    WarpTileIterator,
    SharedLoadIterator,
    OutputOp,
    Padding
  >;
};

}  // namespace maskedml

// Convolution with at most 16 output channels
template <typename TBShape, typename WarpShape, int Stages,
          typename OutputOp = cutlass::epilogue::thread::LinearCombination<int64_t, 1, int64_t, int64_t>>
struct Conv2DImplicitGemm16 {
  using Base = cutlass::conv::kernel::DefaultConv2dFprop<
      int64_t, cutlass::layout::TensorNHWC,
      int64_t, cutlass::layout::TensorNHWC,
      int64_t, cutlass::layout::TensorNHWC,
      int64_t,
      cutlass::arch::OpClassSimt,
      cutlass::arch::Sm80,
      TBShape, WarpShape, cutlass::gemm::GemmShape<1, 1, 1>,
      OutputOp,
      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
      Stages,
      cutlass::arch::OpMultiplyAdd,
      cutlass::conv::IteratorAlgorithm::kOptimized>;

  using Epilogue = typename maskedml::EpilogueSimt16<
      TBShape, typename Base::WarpMmaSimtOp, OutputOp, 1>::Epilogue;

  using Kernel = cutlass::conv::kernel::ImplicitGemmConvolution<
      typename Base::Mma, Epilogue,
      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
      cutlass::conv::Operator::kFprop>;

  using Device = cutlass::conv::device::ImplicitGemmConvolution<Kernel>;
};

enum class ConvTile { NONE, CONV_3X3, CONV_1X1 };

static ConvTile conv_transition_tile(Conv2DParams const& p) {
    static const int major = [] {
        int dev = 0, major = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        return major;
    }();
    if (major == 9 && p.CI == 32 && p.CO == 64 && p.H == 16 && p.W == 16 &&
        p.strideH == 2 && p.N <= 256)
        return p.FH == 3 ? ConvTile::CONV_3X3 : p.FH == 1 ? ConvTile::CONV_1X1 : ConvTile::NONE;
    if (major == 12) {
        if (p.CI == 16 && p.CO == 32 && p.H == 32 && p.W == 32 &&
            p.FH == 3 && p.strideH == 2 && p.N <= 16)
            return ConvTile::CONV_3X3;
        if (p.CI == 32 && p.CO == 64 && p.H == 16 && p.W == 16 &&
            p.strideH == 2) {
            if (p.FH == 3 && p.N <= 64) return ConvTile::CONV_3X3;
            if (p.FH == 1 && p.N <= 192) return ConvTile::CONV_1X1;
        }
    }
    return ConvTile::NONE;
}

void cutlass_conv2d64(Conv2DParams const &p, int64_t *d_I, int64_t *d_F, int64_t *d_C) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    if (maskedml::conv2d_direct_try(p, d_I, d_F, d_C, stream)) {
        cudaError_t r = cudaGetLastError();
        if (r != cudaSuccess)
            std::cerr << "direct conv kernel failed: "
              << cudaGetErrorString(r) << std::endl;
        return;
    }
    typedef cutlass::gemm::GemmShape<64, 32, 8>  SmallN_TB;
    typedef cutlass::gemm::GemmShape<128, 64, 8> LargeN_TB;
    typedef cutlass::gemm::GemmShape<32, 32, 8>  Warp32;
    typedef cutlass::gemm::GemmShape<128, 16, 8> N16_TB;
    typedef cutlass::gemm::GemmShape<32, 16, 8>  WarpN16;
    cutlass::Status st;

    st = cutlass::Status::kErrorNotSupported;
    const ConvTile transition_tile = conv_transition_tile(p);
    if (transition_tile != ConvTile::NONE) {
            if (transition_tile == ConvTile::CONV_3X3)
                st = RunTunedConv2d<Conv2DImplicitGemm16<cutlass::gemm::GemmShape<128, 16, 8>, cutlass::gemm::GemmShape<32, 16, 8>, 4>::Device>(p, d_I, d_F, d_C, stream);
            else if (transition_tile == ConvTile::CONV_1X1)
                st = RunTunedConv2d<Conv2DImplicitGemm_Sm80<int64_t, cutlass::gemm::GemmShape<64, 64, 8>, Warp32, 3>>(p, d_I, d_F, d_C, stream);
            if (st == cutlass::Status::kSuccess) {
                cudaError_t r = cudaGetLastError();
                if (r == cudaSuccess) return;
                std::cerr << "CUTLASS conv kernel failed: " << cudaGetErrorString(r) << std::endl;
            }
            st = cutlass::Status::kErrorNotSupported;
    }
    if (p.CO <= 16)
        st = RunTunedConv2d<Conv2DImplicitGemm16<N16_TB, WarpN16, 3>::Device>(p, d_I, d_F, d_C, stream);
    else if (p.CO <= 32)
        st = RunTunedConv2d<Conv2DImplicitGemm_Sm80<int64_t, SmallN_TB, Warp32, 3>>(p, d_I, d_F, d_C, stream);
    else if ((long long)p.N * p.OH * p.OW >= 32768)
        st = RunTunedConv2d<Conv2DImplicitGemm_Sm80<int64_t, cutlass::gemm::GemmShape<64, 64, 8>, Warp32, 3>>(p, d_I, d_F, d_C, stream);
    else
        st = RunTunedConv2d<Conv2DImplicitGemm_Sm80<int64_t, LargeN_TB, Warp32, 3>>(p, d_I, d_F, d_C, stream);
    if (st != cutlass::Status::kSuccess)
        throw std::runtime_error("conv2d64: CUTLASS cannot run this shape");
    cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess) {
        std::cerr << "CUTLASS conv kernel failed: "
          << cudaGetErrorString(result) << std::endl;
    }
}
