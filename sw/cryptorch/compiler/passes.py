"""Rewrites: a call of a target is replaced by the graph of forward()."""

import torch
from torch import nn

from cryptorch.compiler.graph import aten, is_secret, masked


class Rewrite(nn.Module):
    targets = ()

    def applies(self, node):
        return True


class SecretInput(Rewrite):
    def applies(self, node):
        return is_secret(node.args[0])


class WherePass(Rewrite):
    targets = (aten.where.self,)

    def forward(self, cond, x, y):
        return y + (x - y) * cond


class ReluPass(Rewrite):
    targets = (aten.relu_.default, aten.relu.default)

    def forward(self, x):
        return masked.relu(x)


class LePass(Rewrite):
    targets = (aten.le.Scalar, aten.le.Tensor)

    def forward(self, x, y):
        return ~(y - x < 0)


class DivPass(Rewrite):
    targets = (aten.div.Tensor,)

    def applies(self, node):
        return is_secret(node.args[1])

    def forward(self, x, y):
        return x * y.reciprocal()


class SoftmaxPass(Rewrite):
    targets = (aten.softmax.int,)

    def __init__(self, T):
        super().__init__()
        self.T = T

    def forward(self, x, dim):
        return masked.softmax(x, dim, self.T)


class LogSoftmaxPass(Rewrite):
    targets = (aten._log_softmax.default,)

    def forward(self, x, dim, half_to_float):
        logits = x - torch.amax(x, dim=dim, keepdim=True)
        return logits - logits.exp().sum(dim=dim, keepdim=True).log()


class LayerNormPass(SecretInput):
    targets = (aten.layer_norm.default,)

    def forward(self, x, shape, gamma, beta, eps, cudnn=True):
        return masked.layernorm(x, gamma, beta, eps)


class RmsNormPass(SecretInput):
    targets = (aten.rms_norm.default,)

    def forward(self, x, shape, w, eps):
        return x * masked.invert_sqrt(masked.sqsum(x), shape[-1], eps) * w


class AddmmPass(Rewrite):
    targets = (aten.addmm.default,)

    def forward(self, x, a, b):
        return torch.mm(a, b) + x


class SignPass(Rewrite):
    targets = (aten.sign.default,)

    def forward(self, x):
        return (1 - 2 * (x < 0)).type_as(x)


class GeluPass(Rewrite):
    targets = (aten.gelu.default,)

    def forward(self, x):
        return masked.gelu(x)


class SiluPass(Rewrite):
    targets = (aten.silu.default,)

    def forward(self, x):
        return masked.silu_poly(x, None)


class ExpPass(SecretInput):
    targets = (aten.exp.default,)

    def __init__(self, approx, T=8):
        super().__init__()
        self.approx, self.T = approx, T

    def forward(self, x):
        return (masked.exp_chain if self.approx == "chain" else masked.exp)(x, self.T)


class LogPass(Rewrite):
    targets = (aten.log.default,)

    def __init__(self, T=2):
        super().__init__()
        self.T = T

    def forward(self, x):
        return masked.log(x, self.T)


class RsqrtPass(SecretInput):
    targets = (aten.rsqrt.default,)

    def forward(self, x):
        return masked.rsqrt(x)


class ReciprocalPass(SecretInput):
    targets = (aten.reciprocal.default,)

    def forward(self, x):
        return masked.reciprocal(x)


class TanhPass(Rewrite):
    targets = (aten.tanh.default,)

    def forward(self, x):
        return (x * 2).sigmoid() * 2 - 1


class SigmoidPass(Rewrite):
    targets = (aten.sigmoid.default,)

    def forward(self, x):
        sign = x.sign()
        y = 1 / ((-(sign * x)).exp() + 1)
        return y * ((sign + 1) / 2) + (1 - y) * (-(sign - 1) / 2)


def library(config):
    return [
        WherePass(),
        ReluPass(),
        LePass(),
        DivPass(),
        SoftmaxPass(config.softmax_iters),
        LogSoftmaxPass(),
        LayerNormPass(),
        RmsNormPass(),
        AddmmPass(),
        SignPass(),
        GeluPass(),
        SiluPass(),
        ExpPass(config.exp),
        LogPass(),
        RsqrtPass(),
        ReciprocalPass(),
        TanhPass(),
        SigmoidPass(),
    ]
