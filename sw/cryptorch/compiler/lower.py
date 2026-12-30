"""Fixed-point arithmetic on shares: 64-bit integers for each value, and one of our operators for each secret one."""

import math
import operator

import torch
from torch.fx import Node

from cryptorch.compiler import backward, folds
from cryptorch.compiler.graph import aten, calls, complete, emit, fetch_attr, finish, insert_after, is_masked
from cryptorch.compiler.graph import is_secret, masked, name, scale_of, shape
from cryptorch.compiler.rewrite import propagate_secret

ADDITIVE = ("add", "add_", "sub", "sub_", "rsub", "bitwise_not")
KEEP_SCALE = "embed_masked exp exp_chain log reciprocal rsqrt gelu relu silu_poly layernorm softmax".split()
PACKED = ("linear", "mm", "matmul", "conv2d")  # kernels that take 16-bit and 32-bit weights


def lower(module, config, shared=None):
    """Return the new names of the parameters and the scales of the secret outputs.

    The two shares of a secret value are stacked along the first dimension.
    """
    _double_batch(module)
    _split_bias(module)
    backward.expand_convolution(module)
    backward.expand_batch_norm(module)
    for n in calls(module):
        if name(n) == "lt" and n.args[1] == 0:
            n.target, n.args = masked.ltz, n.args[:1]
    names = _encode(module, config, _embeddings(module), shared)
    _constants(module)
    finish(module)
    _rescale(module)
    finish(module)
    _use_shared_operators(module)
    backward.reduce_statistics(module)
    for n in calls(module):
        if n.target is masked.div and not is_secret(n):
            n.target, n.kwargs = aten.div.Scalar_mode, {"rounding_mode": "trunc"}
    folds.fold(module, config, shared)
    finish(module)
    (output,) = (n for n in module.graph.nodes if n.op == "output")
    return names, {i: scale_of(n) for i, n in enumerate(output.args[0]) if is_secret(n)}


def _double_batch(module):
    for n in calls(module):
        if name(n) in ("reshape", "view", "expand"):
            first, *rest = n.args[1]
            if isinstance(first, int) and (first > 1 or first == 1 and is_secret(n.args[0])):
                n.args = (n.args[0], (2 * first, *rest), *n.args[2:])


def _split_bias(module):
    graph = module.graph
    for n in calls(module):
        if name(n) == "convolution":
            n.target, n.args = aten.conv2d.default, (*n.args[:3], list(n.args[3]), list(n.args[4]))
        if name(n) in ("conv2d", "linear") and len(n.args) > 2 and n.args[2] is not None:
            bias = n.args[2]
            bias.meta["encoding_scale"] = scale_of(n)
            n.args = (*n.args[:2], None, *n.args[3:])
            with graph.inserting_before(n):
                for dim in (0, 2, 3) if name(n) == "conv2d" else (0,):
                    bias = emit(graph, aten.unsqueeze.default, bias, dim, like=bias, same_shape=False)
            insert_after(graph, n, aten.add.Tensor, bias)
    finish(module)


def _embeddings(module):
    """Look up secret indices with our operator; return the number of rows for each input that is an index"""
    rows = {}
    for n in calls(module):
        if n.target is masked.embed.default:
            ids, table, real, pad = complete(n.args, None, None, None, -1)
        elif n.target is aten.embedding.default:
            table, ids, real, pad = *n.args[:2], None, -1
        else:
            continue
        if is_secret(ids):
            n.target, n.args, n.kwargs = masked.embed_masked, (table, ids, real, pad), {}
            rows[ids] = fetch_attr(table.target, module).shape[0]
    return rows


def _encode(module, config, index_rows, shared):
    """Share the secret inputs and parameters and encode the public ones"""
    graph, names = module.graph, {}
    for n in list(graph.nodes):
        if n.op == "placeholder":
            scale = 1 if n in index_rows else scale_of(n)
            if n.name in config.pre_shared_inputs:
                n.meta["encoding_scale"] = scale
                n.meta["cache"] = n not in index_rows
            elif n in index_rows:
                insert_after(graph, n, masked.encrypt_index, index_rows[n], scale=scale)
            else:
                insert_after(graph, n, masked.encrypt if is_secret(n) else masked.encode, scale)
        elif n.op == "get_attr":
            value = fetch_attr(n.target, module)
            if scale_of(n) == -1:
                (n.meta["encoding_scale"],) = {scale_of(u) for u in n.users}
            if is_secret(n):
                new = f"{n.name}_encrypted"
                shares = masked.encrypt(value, scale_of(n))
                module.register_buffer(new, shares.reshape(2, *value.shape) if "running_" in n.name else shares)
            else:
                new = f"{n.name}_encoded"
                module.register_parameter(new, _encoded(n, value, config, shared))
            names[n.target] = n.target = new
    return names


def _encoded(node, value, config, shared):
    scale = scale_of(node)
    if shared is not None and value in shared and shared[value][0] == scale:
        return shared[value][1]
    encoded = (value * scale).long()
    if config.weight_pack and encoded.numel() and all(name(u) in PACKED for u in node.users):
        low, high = int(encoded.min()), int(encoded.max())
        for dtype in (torch.int32, torch.int16):
            if torch.iinfo(dtype).min <= low and high <= torch.iinfo(dtype).max:
                encoded = encoded.to(dtype)
    encoded = torch.nn.Parameter(encoded, requires_grad=False)
    if shared is not None:
        shared[value] = scale, encoded
    return encoded


def _constants(module):
    """The gradient of the loss with respect to itself is a public constant"""
    graph, found = module.graph, False
    for n in calls(module):
        if name(n) == "full_like":
            options = dict(dtype=torch.int64, device=next(module.parameters()).device)
            with graph.inserting_before(n):
                one = emit(graph, aten.full.default, [], int(n.args[1] * scale_of(n)), like=n, **options)
            one.meta["owner"] = [True, True]
            n.replace_all_uses_with(one)
            graph.erase_node(n)
            found = True
    if found:
        propagate_secret(module)


def _operands(node):
    """Positions of the arguments that are tensors or numbers, not sizes or options"""
    if name(node) == "type_as":
        return [0]
    number = lambda t: isinstance(t, (torch.TensorType, torch.NumberType))
    types = [a.type for a in node.target._schema.arguments[: len(node.args)]]
    return [i for i, t in enumerate(types) if number(t) or isinstance(t, torch.ListType) and number(t.getElementType())]


def _rescale(module):
    """Encode the constants, divide each product by the surplus scale, and select the products of two secret values"""
    for n in calls(module):
        op = name(n)
        if is_masked(n):
            scale = scale_of(n.args[0])
            if op == "ltz":
                n.meta["encoding_scale"] = 1
            elif op == "sqsum":
                n.meta["encoding_scale"] = scale**2
            elif op == "invert_sqrt":
                n.meta["encoding_scale"] = math.isqrt(scale)
            elif op in KEEP_SCALE:
                n.meta["encoding_scale"] = scale
            continue
        if op == "full":
            continue
        operands = [n.args[i] for i in _operands(n)]
        if len(operands) == 1:
            x = operands[0]
            n.meta["encoding_scale"] = max(map(scale_of, x)) if isinstance(x, (list, tuple)) else scale_of(x)
            if op in ("amax", "adaptive_avg_pool2d") and is_secret(x):
                n.target = getattr(masked, op)
            continue
        a, b = operands
        scale_a, scale_b = scale_of(a), scale_of(b)
        if op in ("div", "div_"):  # by a public integer
            n.target, n.args = masked.div, (a, int(b))
            n.meta["encoding_scale"] = scale_a
            continue
        divisor = 0
        if scale_a is None or scale_b is None:
            scale = scale_a or scale_b
            if scale > 1 and (op in ADDITIVE or isinstance(a, float) or isinstance(b, float)):
                n.args = tuple(x if isinstance(x, Node) else round(x * scale) for x in (a, b))
                if op not in ADDITIVE:
                    divisor = scale**2 // scale_of(n)
            else:
                n.meta["encoding_scale"] = scale
        elif op in ADDITIVE:
            assert scale_a == scale_b == scale_of(n), n.format_node()
        elif min(scale_a, scale_b) > 1:
            divisor = scale_a * scale_b // scale_of(n)
        else:
            n.meta["encoding_scale"] = max(scale_a, scale_b)
        if op not in ADDITIVE and is_secret(a) and is_secret(b):
            _secret_product(n, op)
        if divisor:
            insert_after(module.graph, n, masked.div, divisor)


def _secret_product(node, op):
    if op == "mm":
        x, weight = node.args
        transposed = 0
        while name(weight) in ("t", "transpose", "permute"):
            weight, transposed = weight.args[0], transposed + 1
        if weight.op == "get_attr":
            node.target, node.args = masked.linear if transposed % 2 else masked.matmul_shared, (x, weight)
        else:
            node.target = masked.matmul_wgrad
    elif op in ("mul", "matmul", "conv2d"):
        node.target = getattr(masked, op)
        if node.meta.get("flip_hw"):
            node.kwargs = {"flip_hw": True}
    else:
        raise NotImplementedError(node.format_node())


def _use_shared_operators(module):
    """Sums with public values, and sums and means over dimensions"""
    graph = module.graph
    for n in calls(module):
        op, secret = name(n), [is_secret(a) for a in n.args[:2]]
        if is_masked(n):
            continue
        if op in ("to", "type_as", "dropout"):
            n.replace_all_uses_with(n.args[0])
            graph.erase_node(n)
        elif not any(secret):
            continue
        elif op in ("add", "add_"):
            assert secret[0], n.format_node()
            public = masked.addTensor if isinstance(n.args[1], Node) else masked.addScalar
            n.target = masked.addTensorShared if secret[1] else public
        elif op in ("sub", "sub_") and secret == [False, True]:
            n.target, n.args = masked.rsubTensor, (n.args[1], n.args[0])
        elif op in ("sub", "sub_") and not secret[1]:
            n.target = masked.subScalar
        elif op == "rsub" and not secret[1]:
            n.target = masked.rsubScalar
        elif op == "bitwise_not":
            n.target, n.args = masked.rsubScalar, (n.args[0], 1)
        elif op == "sum":
            _sum(graph, n)
        elif op == "mean":
            n.target = aten.sum.dim_IntList
            insert_after(graph, n, masked.div, math.prod(shape(n.args[0])) // math.prod(shape(n)))
    module.graph.lint()


def _sum(graph, node):
    """A sum over the batch is taken for each share"""
    x, dims, keepdim = (*node.args, False)[:3]
    if dims and 0 not in dims:
        return
    with graph.inserting_before(node):
        total = emit(graph, aten.sym_size.int, x, 0, like=node, scale=1, same_shape=False)
        half = emit(graph, operator.floordiv, total, 2, like=node, scale=1, same_shape=False)
        total.meta["owner"] = half.meta["owner"] = [True, True]
        parts = (0, half), (half, total)
        shares = [emit(graph, aten.slice.Tensor, x, 0, *p, like=node, same_shape=False) for p in parts]
        sums = [emit(graph, node.target, s, dims, keepdim, like=node) for s in shares]
        if not keepdim:
            target, size = (aten.unsqueeze.default, 0) if dims else (aten.view.default, [1])
            sums = [emit(graph, target, s, size, like=node, same_shape=False) for s in sums]
        both = emit(graph, aten.cat.default, sums, 0, like=node)
        both.meta["share_reduced"] = True
    node.replace_all_uses_with(both)
    graph.erase_node(node)
