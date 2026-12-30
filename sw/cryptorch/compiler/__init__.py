"""compile(): the masked version of a model."""

from dataclasses import dataclass

import torch

from cryptorch.compiler import folds
from cryptorch.compiler.config import CompileConfig
from cryptorch.compiler.export import export
from cryptorch.compiler.fuse import fuse_conv_bn
from cryptorch.compiler.graph import calls, get_op_info, is_secret
from cryptorch.compiler.lower import lower
from cryptorch.compiler.passes import library
from cryptorch.compiler.rewrite import mark_secret, rewrite

NONLINEAR = "relu relu_ gelu silu sigmoid tanh softmax log_softmax _log_softmax layer_norm rms_norm".split()
NONLINEAR += "exp log reciprocal rsqrt sqrt pow".split()


@dataclass
class Compiled:
    """The module returns shares: party 0, then party 1 along the first dimension"""

    module: torch.fx.GraphModule
    names: dict  # parameter -> name of its encoded or shared version in the module
    output_scales: dict  # output -> its fixed-point scale


def compile(model, args=None, *, secrets, config=CompileConfig(), shared=None):
    """Mask a model, or a graph of torch.export.

    `secrets` are the names of the secret inputs.
    Compilations with the same dictionary `shared` use the same encoded weights.
    """
    module = model if isinstance(model, torch.fx.GraphModule) else export(model, args)
    fuse_conv_bn(module)
    if config.grad_scale:
        attributes = [n.name for n in module.graph.nodes if n.op == "get_attr"]
        secrets = [*secrets, *(n for n in attributes if "num_batches_tracked" not in n)]
    mark_secret(module, secrets)
    ops, secret_ops = _operators(module)
    rewrite(module, library(config))
    folds.silu_products(module)
    ops, secret_ops = (sorted(a | b) for a, b in zip((ops, secret_ops), _operators(module)))
    print(f"ops({len(ops)}): {', '.join(ops)}\nsecret_ops: {', '.join(secret_ops)}")
    _set_scales(module, config)
    names, output_scales = lower(module, config, shared)
    nonlinear = [
        n for n in calls(module) if get_op_info(n.target)[0] == "aten" and get_op_info(n.target)[1] in NONLINEAR
    ]
    left = [n.name for n in nonlinear if any(map(is_secret, (n, *n.all_input_nodes)))]
    if left:
        raise NotImplementedError(f"no masked version of {', '.join(left)}")
    folds.direct_calls(module)
    _drop_unused(module)
    return Compiled(module, names, output_scales)


def _drop_unused(module):
    """The parameters before their encoding"""
    used = {n.target for n in module.graph.nodes if n.op == "get_attr"}
    for name, _ in (*module.named_parameters(), *module.named_buffers()):
        if name not in used:
            owner, _, attribute = name.rpartition(".")
            delattr(module.get_submodule(owner), attribute)


def _operators(module):
    names = lambda nodes: {".".join(x for x in get_op_info(n.target)[:2] if x) for n in nodes}
    return names(calls(module)), names(filter(is_secret, calls(module)))


def _set_scales(module, config):
    """Fixed-point scale of each value; -1: the scale of the users"""
    backward = set()
    for n in module.graph.nodes:
        loss_gradient = n.op == "call_function" and get_op_info(n.target)[1] == "full_like"
        if config.grad_scale and (loss_gradient or backward & set(n.all_input_nodes)):
            backward.add(n)
        value = n.meta.get("val")
        if n.op == "get_attr":
            scale = config.weight_scale if "weight" in n.name else 1 if "num_batches_tracked" in n.name else -1
        elif n in backward:
            scale = config.grad_scale
        elif n.op == "placeholder" and isinstance(value, torch.Tensor) and not value.is_floating_point():
            scale = 1
        else:
            scale = config.act_scale
        n.meta["encoding_scale"] = scale
