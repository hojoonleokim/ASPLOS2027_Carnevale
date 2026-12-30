"""LayerNorm, RMSNorm, inverse square root, and rotary embeddings."""

import functools
import math

import torch
from torch import Tensor

from cryptorch.runtime import cuda
from cryptorch.runtime.protocol.operators import fake, operator
from cryptorch.runtime.protocol.share import S, draw, mul

# minimax polynomial of x^(-1/2): constant, then the coefficients of degree 3 to 0
INVERT_SQRT = (
    24576,
    round(-10.823522666555863 * S),
    round(4.740535117601276 * S * S),
    round(-2.1729058273513835 * S),
    round(1.6322182051330008 * S),
)


@functools.cache
def _weights(H):
    """sqrt(H) * 2^((30 - m) / 2) for a sum of H squares whose leading bit is m"""
    return torch.tensor([round(S * math.sqrt(H) * 2.0 ** ((30 - m) / 2)) for m in range(64)], device="cuda")


def _rows(x):
    return x.reshape(x.shape[0], -1).contiguous()


@operator("sqsum")
def sqsum(x: Tensor) -> Tensor:
    return mul(x, x).sum(-1, keepdim=True)


@fake("sqsum")
def _(x):
    return x.new_empty((*x.shape[:-1], 1))


@operator("invert_sqrt")
def invert_sqrt(x: Tensor, H: int, eps: float, pre_scale: int = 1) -> Tensor:
    """(x / H + eps)^(-1/2)"""
    seeds, b, o = draw(12)
    inputs = _rows(x), _weights(H), round(eps * H * S * S)
    options = dict(device_seeds=b, seed_offset=o, pre_scale=pre_scale)
    out = cuda.invsqrt_chain.invsqrt_chain_fused(*inputs, *INVERT_SQRT, S, seeds, **options)
    return out.reshape(x.shape)


@operator("rsqrt")
def rsqrt(x: Tensor) -> Tensor:
    return invert_sqrt(x.reshape(-1, 1), 1, 0.0, pre_scale=S).reshape(x.shape)


@operator("layernorm")
def layernorm(x: Tensor, gamma: Tensor, beta: Tensor, eps: float) -> Tensor:
    H = x.shape[-1]
    seeds, b, o = draw(14)
    inputs = x.reshape(-1, H).contiguous(), gamma.contiguous(), beta.contiguous(), _weights(H), round(eps * H * S * S)
    out = cuda.layernorm_nt.layernorm_nt_fused(*inputs, *INVERT_SQRT, S, seeds, device_seeds=b, seed_offset=o)
    return out.reshape(x.shape)


@operator("rmsnorm_nt")
def rmsnorm(x: Tensor, w: Tensor, H: int, eps: float, scale: int) -> Tensor:
    seeds, b, o = draw(14)
    inputs = _rows(x), w, H, _weights(H), round(eps * H * S * S)
    return cuda.rmsnorm_nt.rmsnorm_nt_fused(*inputs, *INVERT_SQRT, scale, seeds, b, o).reshape(x.shape)


@operator("rmsnorm_nt2")
def rmsnorm2(x: Tensor, w: Tensor, y: Tensor, v: Tensor, H: int, eps: float, scale: int) -> tuple[Tensor, Tensor]:
    """Two normalizations in one kernel"""
    seeds, b, o = draw(28)
    inputs = _rows(x), w, _rows(y), v, H, _weights(H), round(eps * H * S * S)
    a, c = cuda.rmsnorm_nt.rmsnorm_nt2_fused(*inputs, *INVERT_SQRT, scale, seeds, b, o)
    return a.reshape(x.shape), c.reshape(y.shape)


@operator("rope")
def rope(x: Tensor, cos: Tensor, sin: Tensor, scale: int) -> Tensor:
    (seed,), b, o = draw()
    return cuda.rope.rope_fused(x, cos, sin, scale, seed, b, o)


@operator("pubmul_div")
def scale_columns(x: Tensor, w: Tensor, scale: int) -> Tensor:
    """x * w / scale with a public vector w"""
    (seed,), b, o = draw()
    return cuda.rope.pubmul_div(x.contiguous(), w, scale, seed, b, o)
