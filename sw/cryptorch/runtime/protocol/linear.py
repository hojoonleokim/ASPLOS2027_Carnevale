"""Matrix products and convolutions."""

import functools
from typing import List, Optional

import torch
from torch import Tensor

from cryptorch.runtime import cuda
from cryptorch.runtime.protocol.operators import declare, operator
from cryptorch.runtime.protocol.share import draw, truncate, uniform

declare("conv2d_div_bias(Tensor x, Tensor w, int[] stride, int[] padding, int k, Tensor bias) -> Tensor")


def _matmul(x, y, scale=1):
    """[2, M, K] @ [2, K, N] / scale, both secret"""
    M, K, N = *x.shape[1:], y.shape[2]
    seeds, b, o = draw(3 if scale > 1 else 2)
    r, s, t = (*seeds, 0)[:3]
    right = cuda.wgrad.pm_rhs(y.contiguous(), r, b, o)
    products = torch.empty(2, M, 2 * N, dtype=torch.int64, device="cuda")
    pitches, strides = (K, 2 * N, 2 * N), (M * K, 0, M * 2 * N)
    cuda.gemm_int.matmul64_strided(x.contiguous(), right, products, M, K, 2 * N, *pitches, *strides, 2)
    return cuda.wgrad.pm_fin(products, s, scale.bit_length() - 1, t, b, o).reshape(-1, N)


@operator("matmul_shared")
def matmul_shared(x: Tensor, y: Tensor) -> Tensor:
    return _matmul(*(t.reshape(2, -1, t.shape[1]) for t in (x, y)))


@operator("linear")
def linear(x: Tensor, w: Tensor) -> Tensor:
    return _matmul(x.reshape(2, -1, x.shape[1]), w.reshape(2, -1, w.shape[1]).transpose(1, 2))


@operator("matmul_wgrad")
def matmul_wgrad(x: Tensor, y: Tensor, scale: int = 1) -> Tensor:
    """Gradient of the weights of a linear layer, divided by scale; the batch dimension of x is the last"""
    return _matmul(x.reshape(x.shape[0], 2, -1).transpose(0, 1), y.reshape(2, -1, y.shape[1]), scale)


def _conv_shape(x, w, stride, padding):
    N, _, *size = x.shape
    return N, *((n + 2 * p - k) // s + 1 for n, p, k, s in zip(size, padding, w.shape[2:], stride)), w.shape[0]


def _nhwc(x):
    return x.permute(0, 2, 3, 1).contiguous()


def _filter(w):
    return w.shape[0], *w.shape[2:]


def _conv2d_int(x, w, stride, padding):
    out = torch.empty(_conv_shape(x, w, stride, padding), dtype=torch.int64, device="cuda")
    size = *x.shape, *_filter(w), stride[0], padding[0]
    cuda.conv2d_int.conv2d64(_nhwc(x), _nhwc(w), out, *size)
    return out.permute(0, 3, 1, 2)


@operator("conv2d")
def conv2d(
    x: Tensor, w: Tensor, stride: List[int], padding: List[int], scale: int = 1, flip_hw: bool = False
) -> Tensor:
    """Convolution with secret weights, divided by scale"""
    if cuda.HOPPER:
        seeds, b, o = draw(3 if scale > 1 else 2)
        r, s, t = (*seeds, 0)[:3]
        return cuda.nonllm_tc.conv_ss_tc(x, w, *stride, *padding, r, s, b, o, True, flip_hw, scale.bit_length() - 1, t)
    if flip_hw:
        w = w.flip(2, 3)
    (x0, x1), (w0, w1) = x.chunk(2), w.chunk(2)
    r = uniform(w0.shape)
    w0, w1 = w0 + r, w1 - r
    a, b, c, d = (_conv2d_int(i, j, stride, padding) for i, j in ((x0, w0), (x0, w1), (x1, w0), (x1, w1)))
    s = uniform(a.shape)
    out = torch.cat([a + s, ((b - s) + c) + d])
    return truncate(out, scale) if scale > 1 else out


@functools.cache
def _packed(w):
    return cuda.nonllm_tc.conv_pub_prep_w(w)


@functools.cache
def _channels_last(w):
    return _nhwc(w)


@operator("conv2d_div")
def conv2d_public(x: Tensor, w: Tensor, stride: List[int], padding: List[int], k: int) -> Tensor:
    """Convolution with public weights, divided by 2^k"""
    (seed,), b, o = draw() if k else ([0], None, 0)
    if cuda.HOPPER:
        return cuda.nonllm_tc.conv_pub_tc(x, *_packed(w), *_filter(w), *stride, *padding, k, 0, seed, b, o)
    out = torch.empty(_conv_shape(x, w, stride, padding), dtype=torch.int64, device="cuda")
    weights = _channels_last(w)
    size = *x.shape, *_filter(w), stride[0], padding[0]
    if k:
        cuda.conv2d_int.conv2d64_pair(_nhwc(x), weights, out, *size, k, seed, b, o)
    else:
        cuda.conv2d_int.conv2d64(_nhwc(x), weights, out, *size)
    return out.permute(0, 3, 1, 2)


@operator("conv2d_wgrad")
def conv2d_wgrad(
    x: Tensor, grad: Tensor, padding: List[int], stride: Optional[List[int]] = None, kernel: Optional[List[int]] = None
) -> Tensor:
    """Gradient of the weights of a convolution"""
    n = x.shape[0] // 2
    Cin, *size = x.shape[1:]
    Cout, *outputs = grad.shape[1:]
    stride = stride or [1, 1]
    kernel = kernel or [i + 2 * p - j + 1 for i, p, j in zip(size, padding, outputs)]
    (r, m), b, o = draw(2)
    if cuda.HOPPER:
        return cuda.nonllm_tc.wgrad_tc_full(x, grad, n, *kernel, *outputs, *padding, *stride, r, m, b, o)
    right = cuda.wgrad.wgrad_rhs(grad, r, n, b, o)
    rows = n * outputs[0] * outputs[1]
    tiles, slices = -(-2 * Cin * kernel[0] * kernel[1] // 64) * -(-2 * Cout // 32), 1
    while slices < 1024 and rows % (2 * slices) == 0 and rows // slices > 64 and tiles * slices < 1024:
        slices *= 2
    products = cuda.wgrad.wgrad_mm(x, right, n, *kernel, *outputs, *padding, *stride, slices)
    return cuda.wgrad.wgrad_fin(products, m, Cout, Cin, *kernel, 0, 0, b, o)


@operator("dilate2d")
def dilate2d(g: Tensor, stride: List[int], output_padding: List[int]) -> Tensor:
    """Zeros between the elements"""
    N, C, *size = g.shape
    size = ((n - 1) * s + 1 + p for n, s, p in zip(size, stride, output_padding))
    out = torch.zeros(N, C, *size, dtype=g.dtype, device=g.device).contiguous(memory_format=torch.channels_last)
    out[:, :, :: stride[0], :: stride[1]] = g
    return out
