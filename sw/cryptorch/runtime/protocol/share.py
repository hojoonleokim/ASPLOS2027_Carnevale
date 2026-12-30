"""Shares: a secret tensor is stored as two halves along the first dimension that add up to it modulo 2^64."""

import math
from typing import List

import torch
from torch import Tensor

from cryptorch.runtime import cuda, rng, seed_buffer
from cryptorch.runtime.protocol.operators import declare, operator

S = 1 << 16  # fixed-point scale of the activations

declare(
    "reshape_shared(Tensor x, int[] shape) -> Tensor",
    "share_broadcast(Tensor x, Tensor like) -> Tensor",
    "rsubTensor(Tensor x, Tensor y) -> Tensor",
    "mul_sub(Tensor x, Tensor y, Tensor z, int scale) -> Tensor",
)


def draw(n=1):
    """n seeds for one kernel: from the host, or as a position in the buffer of a CUDA graph"""
    block = seed_buffer.take_block(n)
    return ([rng.next_seed() for _ in range(n)], None, 0) if block is None else ([1] * n, *block)


def uniform(shape):
    """Random 64-bit integers"""
    (seed,), b, o = draw()
    out = torch.empty(shape, dtype=torch.int64, device="cuda")
    cuda.aes_rng.fill(out.view(-1), seed, 64, b, o)
    return out


def reveal(x):
    a, b = x.chunk(2)
    return a + b


def nhwc(x):
    """[2N, C, H, W] -> [2N, H*W*C]"""
    return x.contiguous(memory_format=torch.channels_last).permute(0, 2, 3, 1).reshape(x.shape[0], -1)


def nchw(x, like):
    n, c, h, w = like.shape
    return x.reshape(n, h, w, c).permute(0, 3, 1, 2)


@operator("encode")
def encode(x: Tensor, scale: int) -> Tensor:
    return (x * scale).long()


@operator("encrypt")
def encrypt(x: Tensor, scale: int) -> Tensor:
    (seed,), b, o = draw()
    return cuda.bn_chain.encrypt_f32_fused(x.contiguous(), scale, seed, b, o)


@operator("div")
def truncate(x: Tensor, divisor: int, nonnegative: bool = False) -> Tensor:
    """Divide by a power of two"""
    k = divisor.bit_length() - 1
    if divisor != 1 << k:
        raise NotImplementedError(f"division by {divisor}, which is not a power of two")
    (seed,), b, o = draw()
    last = x.dim() == 4 and not x.is_contiguous() and x.is_contiguous(memory_format=torch.channels_last)
    y = x.permute(0, 2, 3, 1) if last else x.contiguous()
    out = cuda.ts.ts_trunc(y.reshape(-1), k, 0 if nonnegative else 2, seed, b, o).reshape(y.shape)
    return out.permute(0, 3, 1, 2) if last else out


@operator("mul")
def mul(x: Tensor, y: Tensor, scale: int = 1) -> Tensor:
    """x * y / scale; the smaller tensor is repeated along the last dimensions"""
    if x.numel() < y.numel():
        x, y = y, x
    lead = next((i for i, (a, b) in enumerate(zip(x.shape, y.shape)) if a != b), y.dim())
    if math.prod(y.shape[lead:]) != 1:
        raise NotImplementedError(f"product of {tuple(x.shape)} and {tuple(y.shape)}")
    (seed,), b, o = draw()
    repeat = math.prod(x.shape[lead:])
    inputs = x.flatten(1).contiguous(), y.flatten(1).contiguous()
    return cuda.pini_mul.pini_mul_fused(*inputs, seed, scale, repeat, None, 1, b, o).reshape(x.shape)


@operator("addTensor")
def add_public(x: Tensor, y: Tensor) -> Tensor:
    a, b = x.chunk(2)
    return torch.cat([a + y, b])


@operator("addScalar")
def add_scalar(x: Tensor, y: int) -> Tensor:
    x = x.clone()
    x[: x.shape[0] // 2] += y
    return x


@operator("subScalar")
def sub_scalar(x: Tensor, y: int) -> Tensor:
    return add_scalar(x, -y)


@operator("rsubScalar")
def rsub_scalar(x: Tensor, y: int) -> Tensor:
    x = -x
    x[: x.shape[0] // 2] += y
    return x


@operator("addTensorShared")
def add_shared(x: Tensor, y: Tensor) -> Tensor:
    if x.dim() == y.dim() and x.shape[0] == y.shape[0]:
        return x + y
    return torch.cat([a + b for a, b in zip(x.chunk(2), y.chunk(2))])


@operator("permute_shared")
def permute_shared(x: Tensor, dims: List[int]) -> Tensor:
    return torch.cat([a.permute(dims).contiguous() for a in x.chunk(2)])
