"""Batch normalization during training, and average pooling."""

from typing import List, Optional

from torch import Tensor

from cryptorch.runtime import cuda
from cryptorch.runtime.protocol.nonlinear import PACK
from cryptorch.runtime.protocol.operators import declare, operator
from cryptorch.runtime.protocol.share import draw, nchw, nhwc

declare("batch_stats(Tensor x, int[] dims, int scale) -> Tensor")


def _statistic(x):
    return x.reshape(2, -1).contiguous()


@operator("bn_fwd_stats")
def statistics(
    x: Tensor, scale: int, old_mean: Tensor, old_var: Tensor, c_new: int, c_old: int, c_unbias: int, eps: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Mean and variance + eps of the batch, and the new running mean and variance"""
    channels = x.shape[1]
    seeds, b, o = draw(2)
    inputs = nhwc(x), old_mean.contiguous(), old_var.contiguous()
    factors = c_new, c_old, c_unbias
    stats, mean, var = cuda.bn_chain.bn_stats_fused(*inputs, channels, scale, eps, *factors, seeds, True, b, o)
    return stats.reshape(4, channels, 1, 1), mean, var


@operator("bn_fwd_apply")
def normalize(x: Tensor, mean: Tensor, rho: Tensor, gamma: Tensor, beta: Tensor, scale: int) -> Tensor:
    """(x - mean) * rho * gamma + beta"""
    (seed, seed2), b, o = draw(2)
    inputs = nhwc(x), _statistic(mean), _statistic(rho), gamma.contiguous(), beta.contiguous()
    out = cuda.bn_chain.bn_fwd_apply_fused(*inputs, x.shape[1], scale, seed, True, b, o, seed2)
    return nchw(out, x)


@operator("bn_fwd_apply_relu_wmask")
def normalize_relu(
    x: Tensor, mean: Tensor, rho: Tensor, gamma: Tensor, beta: Tensor, residual: Optional[Tensor], scale: int
) -> tuple[Tensor, Tensor]:
    """relu((x - mean) * rho * gamma + beta + residual), and shares of 1 where the input of the ReLU is positive"""
    seeds, b, o = draw(3)
    inputs = nhwc(x), _statistic(mean), _statistic(rho), gamma.contiguous(), beta.contiguous()
    residual = None if residual is None else nhwc(residual)
    out, mask = cuda.bn_chain.bn_fwd_apply_relu_wmask_fused(
        *inputs, residual, x.shape[1], scale, 32, PACK(), 0, *seeds, True, True, b, o
    )
    return nchw(out, x), nchw(mask, x)


@operator("bn_bwd")
def gradients(
    g: Tensor, x: Tensor, mean: Tensor, rho: Tensor, gamma: Tensor, c_mul: int, c_div: int, scale: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Gradients of x, beta, and gamma"""
    seeds, b, o = draw(7)
    inputs = nhwc(g), nhwc(x), _statistic(mean), _statistic(rho), gamma.contiguous()
    gx, gb, gg = cuda.bn_chain.bn_bwd_fused(*inputs, x.shape[1], scale, c_mul, c_div, seeds, True, b, o)
    return nchw(gx, x), gb, gg


@operator("bn_bwd_relu")
def relu_gradients(
    g: Tensor, mask: Tensor, x: Tensor, mean: Tensor, rho: Tensor, gamma: Tensor, c_mul: int, c_div: int, scale: int
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """The same for the gradient g * mask, and this product"""
    seeds, b, o = draw(8)
    inputs = nhwc(g), nhwc(mask), nhwc(x), _statistic(mean), _statistic(rho), gamma.contiguous()
    o2 = o + 1 if b is not None else 0
    gx, gb, gg, product = cuda.bn_chain.bn_bwd_relu_fused(
        *inputs, x.shape[1], scale, c_mul, c_div, seeds[1:], seeds[0], True, b, o, o2
    )
    return nchw(gx, x), gb, gg, nchw(product, x)


@operator("adaptive_avg_pool2d")
def average_pool(x: Tensor, size: List[int]) -> Tensor:
    """Average of each channel; the number of pixels is a power of two"""
    N, C, H, W = x.shape
    if list(size) != [1, 1] or H * W & (H * W - 1):
        raise NotImplementedError(f"average pooling of {H} x {W} to {size}")
    k = (H * W).bit_length() - 1
    (seed,), b, o = draw()
    out = cuda.bn_chain.gap2d_ts_fused(nhwc(x).reshape(-1), N // 2, C, H * W, k, seed, True, b, o)
    return out.reshape(N, C, 1, 1)
