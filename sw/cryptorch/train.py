"""Training with secret parameters: the joint graph of the forward and backward pass, and SGD on shares."""

import math
from itertools import groupby

import torch
from torch.export.experimental import _export_forward_backward
from torch.export.graph_signature import OutputKind
from torch.fx.graph import CodeGen

from cryptorch.compiler.export import strip_guards
from cryptorch.runtime.protocol.nonlinear import ltz64
from cryptorch.runtime.protocol.share import mul, reveal, truncate

BATCH_NORM = torch._decomp.get_decompositions(
    [torch.ops.aten._native_batch_norm_legit_functional, torch.ops.aten.native_batch_norm_backward]
)


class _Loss(torch.nn.Module):
    def __init__(self, net, loss):
        super().__init__()
        self.base_model, self.loss = net, loss

    def forward(self, x, y):
        return (self.loss(self.base_model(x), y),)


def export_joint(net, loss, x, y):
    """The graph that returns the loss, the new running statistics, and the gradients, and the list of these outputs"""
    program = _export_forward_backward(torch.export.export(_Loss(net, loss).train(), (x, y)), joint_loss_index=0)
    program = program.run_decompositions(BATCH_NORM)
    module, specs = program.module(), program.graph_signature.output_specs
    module.graph._codegen = CodeGen()
    functions = [n for n in module.graph.nodes if n.op == "call_function"]
    copies = {n.args[0].target: n for n in functions if n.target.__name__.split(".")[0] in ("copy", "copy_")}
    (output,) = (n for n in module.graph.nodes if n.op == "output")
    values = iter(output.args[0])
    new = (copies[s.target].args[1] if s.kind == OutputKind.BUFFER_MUTATION else next(values) for s in specs)
    output.args = (tuple(new),)
    for n in copies.values():
        module.graph.erase_node(n)
    module.graph.eliminate_dead_code()
    return strip_guards(module), specs


class SGD:
    """Applies the outputs of a joint graph to the shares of its parameters.

    A step whose loss is not in [-0.01, 100] changes nothing."""

    def __init__(self, compiled, specs, lr, weight_scale):
        scales = compiled.output_scales
        outputs = {kind: [i for i in sorted(scales) if specs[i].kind == kind] for kind in OutputKind}
        (self.loss,) = outputs[OutputKind.LOSS_OUTPUT]
        statistics = outputs[OutputKind.BUFFER_MUTATION]
        gradients = sorted(outputs[OutputKind.GRADIENT_TO_PARAMETER], key=scales.get)
        self.scale = scales[self.loss]
        self.order = [self.loss, *statistics, *gradients]
        tensors = lambda group: [compiled.module.get_buffer(compiled.names[specs[i].target]).view(2, -1) for i in group]
        self.statistics = tensors(statistics)
        self.parameters = []
        for scale, group in groupby(gradients, scales.get):
            factor = lr * weight_scale / scale  # as an integer over 2^shift
            shift = max(1, 24 - math.floor(math.log2(factor)))
            self.parameters.append((tensors(group), round(factor * (1 << shift)), 1 << shift))
        self.state = [*self.statistics, *(t for group, *_ in self.parameters for t in group)]

    def step(self, outputs):
        """Return the loss"""
        loss = outputs[self.loss].reshape(2, 1)
        low, high = -loss, loss.clone()
        low[0] -= int(0.01 * self.scale) + 1
        high[0] -= 100 * self.scale + 1
        valid = mul(ltz64(low), ltz64(high))
        shares = mul(torch.cat([outputs[i].reshape(2, -1) for i in self.order] + [valid], 1), valid)
        valid, loss = reveal(shares[:, -1:])[0], reveal(shares[:, :1])[0]
        keep = (valid != 0).long()
        groups = self.statistics, *(group for group, *_ in self.parameters)
        sizes = [sum(t.shape[1] for t in group) for group in groups]
        statistics, *gradients = shares[:, 1:-1].split(sizes, 1)
        _add(self.statistics, (statistics - torch.cat(self.statistics, 1)) * keep)
        for (tensors, factor, divisor), gradient in zip(self.parameters, gradients):
            _add(tensors, -truncate(gradient * factor, divisor) * keep)
        return loss / self.scale / valid


def _add(tensors, changes):
    for party in range(2):
        torch._foreach_add_([t[party] for t in tensors], changes[party].split([t.shape[1] for t in tensors]))
