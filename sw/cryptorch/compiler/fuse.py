"""Merges each batch normalization into the convolution before it (inference)."""

import torch

from cryptorch.compiler.graph import aten, fetch_attr, finish


def fuse_conv_bn(module):
    graph = module.graph
    for bn in list(graph.nodes):
        if bn.target not in (aten.batch_norm.default, aten.cudnn_batch_norm.default) or bn.args[5]:
            continue
        conv = bn.args[0]
        if conv.target is not aten.conv2d.default or len(conv.users) > 1:
            continue
        weight = fetch_attr(conv.args[1].target, module)
        bias = fetch_attr(conv.args[2].target, module) if len(conv.args) > 2 and conv.args[2] else 0
        gamma, beta, mean, var = (fetch_attr(n.target, module) for n in bn.args[1:5])
        inv = torch.rsqrt(var + bn.args[7])
        module.register_parameter(f"{conv}_w_fused", torch.nn.Parameter(weight * (gamma * inv).reshape(-1, 1, 1, 1)))
        module.register_parameter(f"{conv}_b_fused", torch.nn.Parameter((bias - mean) * inv * gamma + beta))
        conv.args[1].target = f"{conv}_w_fused"
        with graph.inserting_before(conv):
            conv.args = (*conv.args[:2], graph.get_attr(f"{conv}_b_fused"), *conv.args[3:])
        bn.replace_all_uses_with(conv)
        graph.erase_node(bn)
    finish(module)
