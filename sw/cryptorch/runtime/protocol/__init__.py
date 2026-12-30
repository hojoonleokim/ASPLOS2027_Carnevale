"""Masked operators: importing this package registers them as torch.ops.cryptorch.*"""

import torch

from cryptorch.runtime.protocol import attention, batch_norm, index, limbs, linear, nonlinear, norm, share
from cryptorch.runtime.protocol.operators import OPERATORS, fake


@fake(
    "relu", "layernorm", "invert_sqrt", "gelu", "silu_poly", "exp", "exp_chain", "log", "rsqrt", "reciprocal", "softmax"
)
def _same_shape(x, *_, **__):
    return torch.empty_like(x)
