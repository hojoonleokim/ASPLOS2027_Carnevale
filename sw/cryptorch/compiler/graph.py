"""Helpers for torch.fx graphs."""

from functools import reduce

import torch
from torch.fx import Node

aten, masked = torch.ops.aten, torch.ops.cryptorch


def fetch_attr(name, module):
    return reduce(getattr, name.split("."), module)


def get_op_info(target):
    """aten::add.Tensor -> ("aten", "add", "Tensor"); a Python function -> (None, name, None)"""
    if isinstance(target, torch._ops.OpOverload):
        return (*target._schema.name.split("::"), target._overloadname or "default")
    if isinstance(target, torch._ops.OpOverloadPacket):
        return (*target._qualified_op_name.split("::"), "default")
    return None, target.__name__, None


def calls(module):
    return [n for n in module.graph.nodes if n.op == "call_function"]


def is_call(node, *targets):
    return isinstance(node, Node) and node.op == "call_function" and node.target in targets


def name(node):
    """The name of the operator that a node calls"""
    return get_op_info(node.target)[1] if isinstance(node, Node) and node.op == "call_function" else None


def is_masked(node):
    return get_op_info(node.target)[0] == "cryptorch"


def is_secret(node):
    return isinstance(node, Node) and False in node.meta["owner"]


def complete(args, *defaults):
    """The arguments with the default values of those that are missing"""
    return (*args, *defaults[len(args) :])


def only_user(node):
    return next(iter(node.users)) if len(node.users) == 1 else None


def shape(node):
    value = node.meta.get("val", node.meta.get("tensor_meta")) if isinstance(node, Node) else None
    return tuple(value.shape) if hasattr(value, "shape") else None


def scale_of(node):
    """The fixed-point scale of an argument; None for a number"""
    return node.meta["encoding_scale"] if isinstance(node, Node) else None


def emit(graph, target, *args, like, scale=None, same_shape=True, **kwargs):
    """Insert a call whose value has the owner, the scale and the shape of the node `like`"""
    node = graph.call_function(target, args, kwargs)
    keys = ("owner", "encoding_scale", "val") if same_shape else ("owner", "encoding_scale")
    node.meta = {k: like.meta[k] for k in keys if k in like.meta}
    if scale is not None:
        node.meta["encoding_scale"] = scale
    return node


def insert_after(graph, node, target, *args, scale=None, **kwargs):
    """target(node, *args) takes the place of the node"""
    with graph.inserting_after(node):
        new = emit(graph, target, node, *args, like=node, scale=scale, **kwargs)
    node.replace_all_uses_with(new)
    new.args = (node, *args)
    return new


def replace(graph, node, target, *args, drop=(), scale=None, **kwargs):
    """Put a call in place of the node and of the nodes in `drop`, which lead to it"""
    with graph.inserting_before(node):
        new = emit(graph, target, *args, like=node, scale=scale, **kwargs)
    node.replace_all_uses_with(new)
    for n in (node, *drop):
        graph.erase_node(n)
    return new


def finish(module):
    module.graph.eliminate_dead_code()
    module.graph.lint()
    module.recompile()
