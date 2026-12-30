"""Nonlinear functions."""

from typing import Optional

import torch
from torch import Tensor

from cryptorch.runtime import cuda
from cryptorch.runtime.protocol.operators import declare, operator
from cryptorch.runtime.protocol.share import S, draw, mul, nchw, nhwc, truncate

declare("relu_wmask(Tensor x, Tensor? residual) -> (Tensor, Tensor)")


def PACK():
    """Two or more comparisons in one 64-bit word"""
    return not cuda.LLM


def fixed(*values, scale=S):
    return [round(v * scale) for v in values]


@operator("ltz")
def ltz(x: Tensor) -> Tensor:
    """Shares of 1 where x < 0 and of 0 elsewhere"""
    (seed,), b, o = draw()
    return cuda.ltz.ltz_fused(x.flatten(1).contiguous(), 32, seed, PACK(), True, b, o).reshape(x.shape)


def ltz64(x):
    """The same for values that need all 64 bits"""
    (seed,), b, o = draw()
    return cuda.ltz.ltz_fused(x.contiguous(), 64, seed, False, True, b, o)


@operator("relu")
def relu(x: Tensor, residual: Optional[Tensor] = None, k: int = 0, bias: Optional[Tensor] = None) -> Tensor:
    """relu(x / 2^k + bias + residual)"""
    channels = x.shape[1]
    if bias is None:
        bias = torch.zeros(channels, dtype=torch.int64, device=x.device)
    seeds, b, o = draw(2)
    images = nhwc(x)
    residual = None if residual is None else nhwc(residual)
    out = cuda.relu.relu_ts_fused_cl(
        images, channels, 32, seeds[1], residual, 0, k, seeds[0], bias.reshape(-1), True, b, o
    )
    return nchw(out, x)


# polynomial of x / 3 (coefficients of degree 0, 1, 2, 4, and 6), and 1 / 3
GELU = fixed(0.008457623257611, -1.5, 3.2466542278595, -3.0652781881780, 1.326224564578, 0.3333333)


@operator("gelu")
def gelu(x: Tensor) -> Tensor:
    seeds, b, o = draw(3)
    out = cuda.gelu_ltz.gelu_ltz_fused(x.flatten(1).contiguous(), S, *GELU, 32, PACK(), 0, seeds, True, b, o)
    return out.reshape(x.shape)


# two polynomials, their centers, and the limits of their ranges
SILU = (
    [65808, 157239, -459, -63005, 108990, -79313, -38857, 121694, -29003, -50196],
    [315863, 262438, -1048, 2442, -3959, 5017, -6563, 6472, -365, -3164],
    *(157696, 631808, 315392, 948224),
)


@operator("silu_poly")
def silu(x: Tensor, up: Optional[Tensor] = None) -> Tensor:
    """silu(x) * up"""
    rows = x.shape[0]
    seeds, b, o = draw(16)
    x2, up2 = (t.reshape(rows, -1).contiguous() for t in (x, up))
    out = cuda.silu_poly.silu_poly_fused(x2, up2, S, 32, 16, 0, seeds, True, *SILU, device_seeds=b, seed_offset=o)
    return out.reshape(x.shape)


@operator("exp")
def exp(x: Tensor, T: int) -> Tensor:
    """(1 + x / 2^T)^(2^T) for x <= 0"""
    x2 = x.flatten(1).contiguous()
    half = x2.shape[0] // 2
    y = truncate(x2, 1 << T)
    y[:half] += S
    above = -x2
    above[:half] -= 600 * S
    mask = ltz(above)
    (seed,), b, o = draw()
    return cuda.exp.exp_fused(y, mask, T, S, seed, b, o).reshape(x.shape)


@operator("exp_chain")
def exp_chain(x: Tensor, T: int) -> Tensor:
    seeds, b, o = draw(T)
    return cuda.loss_chain.exp_chain_fused(x.flatten(1).contiguous(), T, S, seeds, b, o).reshape(x.shape)


@operator("log")
def log(x: Tensor, T: int) -> Tensor:
    """Householder iterations with a series of order 8"""
    seeds, b, o = draw(8 + 16 * T)
    series = fixed(*(1 / k for k in range(2, 9)))
    return cuda.loss_chain.log_chain_fused(x.flatten(1).contiguous(), T, 8, 8, S, seeds, series, b, o).reshape(x.shape)


# minimax polynomial of 1/x: constant, then the coefficients of degree 3 to 0
RECIPROCAL = (
    49152,
    round(-3.5493934142116514 * S),
    round(2.6620450606586976 * S * S),
    round(-1.774696707105794 * S),
    round(1.331022530329347 * S),
)


def reciprocal_positive(x):
    seeds, b, o = draw(14)
    options = dict(newton=True, rnd=S // 2, device_seeds=b, seed_offset=o)
    x2 = x.reshape(x.shape[0], -1).contiguous()
    return cuda.recip_np2.recip_np2_fused(x2, *RECIPROCAL, S, seeds, **options).reshape(x.shape)


@operator("reciprocal")
def reciprocal(x: Tensor) -> Tensor:
    """1 / |x|"""
    x2 = x.flatten(1).contiguous()
    sign = ltz(x2) * (-2 * S)
    sign[: x2.shape[0] // 2] += S
    return reciprocal_positive(truncate(mul(x2, sign), S, nonnegative=True)).reshape(x.shape)
