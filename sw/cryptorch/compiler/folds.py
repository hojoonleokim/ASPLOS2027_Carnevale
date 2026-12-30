"""Replaces groups of operators by the merged kernels."""

import operator
from collections import defaultdict

import torch
from torch.fx import Node

from cryptorch.compiler import backward
from cryptorch.compiler.graph import aten, calls, complete, emit, fetch_attr, finish, is_call, is_masked
from cryptorch.compiler.graph import is_secret, masked, name, only_user, replace, scale_of, shape
from cryptorch.runtime import cuda
from cryptorch.runtime.protocol import OPERATORS

CONVOLUTION = None, None, None, [1, 1], [0, 0]  # default arguments


def fold(module, config, shared):
    if config.grad_scale:
        steps = [backward.defer_divisions, truncated_products, residual_relu]
        steps += [backward.relu_masks, backward.relu_gradients, backward.normalizations, backward.batch_norm]
    else:
        steps = [truncated_layers, truncated_products, residual_relu, conv_relu]
        if config.qkv_concat:
            steps.append(lambda module: shared_input_layers(module, shared))
        steps += [softmax_products, scaled_products, causal_masks, repeated_heads]
        steps += [kv_caches, rotary_embeddings, public_products, rms_norms]
    for step in steps:
        step(module)


def direct_calls(module):
    """Call the functions of our operators without the dispatcher"""
    for n in calls(module):
        if is_masked(n):
            if name(n) not in OPERATORS:
                raise NotImplementedError(n.format_node())
            n.target = OPERATORS[name(n)]
    module.recompile()


def _is_sum(node):
    return (
        name(node) in ("add", "addTensorShared") and len(node.args) == 2 and all(isinstance(a, Node) for a in node.args)
    )


def _truncations(module):
    return [n for n in calls(module) if n.target is masked.div and isinstance(n.args[1], int)]


def _decoding(module):
    return any(n.meta.get("cache") for n in module.graph.nodes)


def truncated_layers(module):
    """x * w / 2^k + bias [+ residual]"""
    graph, zeros = module.graph, {}
    for n in _truncations(module):
        inner = n.args[0]
        if is_call(inner, masked.div) and only_user(inner):
            n.args = inner.args[0], inner.args[1] * n.args[1]
            graph.erase_node(inner)
    for n in _truncations(module):
        product, divisor = n.args
        if not is_call(product, aten.conv2d.default, aten.linear.default) or not only_user(product):
            continue
        x, weight, k = *product.args[:2], divisor.bit_length() - 1
        add = only_user(n)
        if add is None or name(add) != "addTensor":
            add = None
        if name(product) == "conv2d":
            _, _, _, stride, padding = complete(product.args, *CONVOLUTION)
            replace(graph, add, masked.conv2d_div_bias, x, weight, stride, padding, k, add.args[1], drop=(n, product))
        elif add:
            replace(graph, add, masked.linear_div_bias, x, weight, k, add.args[1], drop=(n, product))
        else:
            w = fetch_attr(weight.target, module)
            rows = w.shape[0]
            if rows not in zeros:
                zeros[rows] = f"_zero_bias_{rows}"
                device = "cpu" if w.is_meta else w.device
                module.register_buffer(zeros[rows], torch.zeros(rows, dtype=torch.int64, device=device))
            with graph.inserting_before(n):
                zero = graph.get_attr(zeros[rows])
            zero.meta = {"encoding_scale": scale_of(n), "owner": [True, True]}
            replace(graph, n, masked.linear_div_bias, x, weight, k, zero, drop=(product,))
    for n in calls(module):
        add = only_user(n)
        if n.target is masked.linear_div_bias and add is not None and _is_sum(add):
            residual = add.args[1] if add.args[0] is n else add.args[0]
            replace(graph, add, masked.linear_div_bias_res, *n.args, residual, drop=(n,))


def truncated_products(module):
    """Products of two secret values that truncate their result"""
    for n in _truncations(module):
        product, divisor = n.args
        if (
            not isinstance(product, Node)
            or product.op != "call_function"
            or not is_masked(product)
            or not only_user(product)
        ):
            continue
        if name(product) == "conv2d":
            x, weight, _, stride, padding = complete(product.args, *CONVOLUTION)
            product.args = x, weight, stride, padding, divisor
        elif name(product) in ("mul", "matmul", "matmul_wgrad") and len(product.args) == 2:
            product.args = (*product.args, divisor)
            if name(product) == "matmul":
                product.target = masked.matmul_div
        else:
            continue
        product.meta["encoding_scale"] = scale_of(n)
        n.replace_all_uses_with(product)
        module.graph.erase_node(n)


def residual_relu(module):
    """ReLU(a + b)"""
    for n in calls(module):
        relu = only_user(n)
        if (
            _is_sum(n)
            and relu is not None
            and name(relu) == "relu"
            and not any(name(a) == "share_broadcast" for a in n.args)
        ):
            relu.args = n.args
            module.graph.erase_node(n)


def conv_relu(module):
    """ReLU(x * w / 2^k + bias [+ residual]); the bias of a residual that is a convolution moves into the sum"""
    graph = module.graph

    def value(bias):
        while name(bias) == "unsqueeze":
            bias = bias.args[0]
        return fetch_attr(bias.target, module).detach().reshape(1, -1, 1, 1)

    for relu in calls(module):
        if name(relu) != "relu" or name(relu.args[0]) != "conv2d_div_bias":
            continue
        conv, (residual,) = relu.args[0], relu.args[1:] or (None,)
        *layer, k, bias = conv.args
        if name(residual) == "conv2d_div_bias" and only_user(residual):
            module.register_buffer(f"{conv.name}_bias", (value(bias) + value(residual.args[5])).contiguous())
            with graph.inserting_before(residual):
                bias = graph.get_attr(f"{conv.name}_bias")
            bias.meta = {"encoding_scale": scale_of(conv), "owner": [True, True]}
            residual = replace(graph, residual, masked.conv2d_div, *residual.args[:5])
        product = replace(graph, conv, masked.conv2d_div, *layer, 0, scale=scale_of(conv) << k)
        relu.args = product, residual, k, bias
    finish(module)


def silu_products(module):
    """SiLU(x) * y"""
    for n in calls(module):
        if not is_call(n, aten.mul.Tensor):
            continue
        for i, silu in enumerate(n.args[:2]):
            if name(silu) == "silu_poly" and only_user(silu) and isinstance(n.args[1 - i], Node):
                replace(module.graph, n, masked.silu_poly, silu.args[0], n.args[1 - i], drop=(silu,))
                break
    finish(module)


def shared_input_layers(module, shared):
    """One matrix product for the linear layers with the same input (Q, K and V; the two inputs of the SiLU product)"""
    graph, groups = module.graph, defaultdict(list)
    for n in calls(module):
        if n.target is masked.linear_div_bias:
            groups[n.args[0], n.args[2]].append(n)
    for (x, k), layers in groups.items():
        if len(layers) < 2:
            continue
        first = layers[0]
        weights = [fetch_attr(n.args[1].target, module) for n in layers]
        sizes = [w.shape[0] for w in weights]
        weight, bias = f"{first}_weights", f"{first}_biases"
        module.register_parameter(weight, _joined(weights, shared))
        biases = [_bias(n.args[3]) for n in layers]
        values = [fetch_attr(b.target, module) for b, _ in biases]
        if all(b.target.startswith("_zero_bias_") for b, _ in biases):
            bias = f"_zero_bias_{sum(sizes)}"
        if not hasattr(module, bias):
            module.register_buffer(bias, torch.cat([v.reshape(-1) for v in values]))
        with graph.inserting_before(first):
            weight, bias = graph.get_attr(weight), graph.get_attr(bias)
            bias.meta = {"encoding_scale": scale_of(first), "owner": [True, True]}
            joined = emit(graph, masked.linear_div_bias, x, weight, k, bias, like=first, same_shape=False)
            start = 0
            for n, size in zip(layers, sizes):
                n.replace_all_uses_with(emit(graph, aten.slice.Tensor, joined, -1, start, start + size, like=n))
                start += size
        for n, (attribute, views) in zip(layers, biases):
            for old in (n, n.args[1], *views, attribute):
                if not old.users:
                    graph.erase_node(old)
                    if old.op == "get_attr" and not old.target.startswith("_zero_bias_"):
                        delattr(module, old.target)


def _bias(node):
    views = []
    while name(node) == "unsqueeze":
        views.append(node)
        node = node.args[0]
    return node, views


def _joined(weights, shared):
    key = tuple(map(id, weights))
    if shared is None or key not in shared:
        size = sum(w.shape[0] for w in weights), weights[0].shape[1]
        meta = any(w.is_meta for w in weights)
        joined = torch.empty(size, dtype=weights[0].dtype, device="meta") if meta else torch.cat(weights)
        joined = torch.nn.Parameter(joined, requires_grad=False)
        if shared is None:
            return joined
        shared[key] = weights, joined
    return shared[key][1]


def softmax_products(module):
    """softmax(x) * V: the division by the sum of the exponentials comes after the product"""
    graph = module.graph
    if _decoding(module):
        return
    for n in calls(module):
        user = only_user(n)
        if name(n) != "softmax" or user is None or name(user) != "matmul_div":
            continue
        with graph.inserting_before(user):
            parts = emit(graph, masked.softmax_unnorm, *n.args, like=n)
            exp, factor = (emit(graph, operator.getitem, parts, i, like=n) for i in (0, 1))
            out = emit(graph, masked.matmul_div, exp, *user.args[1:], like=user)
        replace(graph, user, masked.mul, out, factor, user.args[2], drop=(n,))


def causal_masks(module):
    """Softmax of scores with a causal mask and left padding; the matrix products skip the masked blocks"""
    graph = module.graph
    starts = next((n for n in graph.nodes if n.op == "placeholder" and n.target == "pad_starts"), None)
    if starts is None and not _decoding(module):
        return
    options = {} if starts is None else {"starts": starts}
    for n in calls(module):
        if name(n) not in ("softmax", "softmax_unnorm"):
            continue
        add = n.args[0]
        scores, mask = add.args
        target = masked.softmax_am if name(n) == "softmax" else masked.softmax_unnorm_am_
        new = replace(graph, n, target, scores, mask, *n.args[1:], drop=(add,), **options)
        if name(n) == "softmax":
            continue
        maskless = cuda.HOPPER and _whole_blocks(scores)
        scores.kwargs = {"causal": 3 if maskless else 1, **options}
        if maskless:
            new.kwargs = {**new.kwargs, "amfree": True}
        for part in list(new.users):
            if part.args[1] == 0:  # the exponentials take the place of the scores
                for product in list(part.users):
                    if name(product) == "matmul_div" and product.args[0] is part:
                        product.kwargs = {"causal": 2, **options}
            part.replace_all_uses_with(new if part.args[1] else scores)
            graph.erase_node(part)


def _whole_blocks(scores):
    (rows, columns), k = shape(scores)[-2:], shape(scores.args[0])[-1]
    blocks = rows % 128 == columns % 128 == k % 128 == 0 and columns & (columns - 1) == 0
    return blocks and 256 <= rows <= columns <= 4096


def scaled_products(module):
    """Q * K^T * c / 2^k"""
    for n in calls(module):
        scale = only_user(n)
        if name(n) != "matmul_div" or len(n.args) != 3 or scale is None or not is_call(scale, aten.mul.Tensor):
            continue
        division = only_user(scale)
        n.args = (*n.args, scale.args[1], division.args[1])
        n.meta["encoding_scale"] = scale_of(division)
        division.replace_all_uses_with(n)
        module.graph.erase_node(division)
        module.graph.erase_node(scale)


def repeated_heads(module):
    """Grouped-query attention: the kernel repeats the heads of K and V"""
    graph = module.graph
    for n in calls(module):
        if name(n) != "matmul_div":
            continue
        y = n.args[1]
        transpose = y if name(y) == "transpose" else None
        view = y.args[0] if transpose else y
        if name(view) not in ("reshape", "view", "_unsafe_view") or name(view.args[0]) != "expand":
            continue
        expand = view.args[0]
        y = expand.args[0].args[0]
        if transpose:
            with graph.inserting_before(n):
                y = emit(graph, aten.transpose.int, y, 2, 3, like=transpose, same_shape=False)
        n.args = (*n.args[:2], *(n.args[2:] + (0, 1))[:3], shape(expand)[2])
        n.args = (n.args[0], y, *n.args[2:])
    finish(module)


def kv_caches(module):
    """Append the new keys and values to the cache in place"""
    for n in calls(module):
        if name(n) == "cat" and isinstance(n.args[0][0], Node) and n.args[0][0].meta.get("cache"):
            cache, new = n.args[0]
            with module.graph.inserting_before(n):
                emit(module.graph, masked.kv_append.default, cache, new, like=n)
            cache.meta["val"] = n.meta["val"]
            n.replace_all_uses_with(cache)
            module.graph.erase_node(n)


def rotary_embeddings(module):
    """x * cos + rotate_half(x) * sin"""
    for n in calls(module):
        if not _is_sum(n) or not all(is_call(a, masked.div) and is_call(a.args[0], aten.mul.Tensor) for a in n.args):
            continue
        (x, cos), (half, sin) = (a.args[0].args for a in n.args)
        if name(half) == "cat" and name(half.args[0][1]) == "slice" and half.args[0][1].args[0] is x:
            replace(module.graph, n, masked.rope, x, cos, sin, n.args[0].args[1])
    finish(module)


def public_products(module):
    """x * w / 2^k with a public vector w"""
    for n in _truncations(module):
        product = n.args[0]
        if not is_call(product, aten.mul.Tensor):
            continue
        for x, w in (product.args, product.args[::-1]):
            if (
                isinstance(w, Node)
                and w.op == "get_attr"
                and not is_secret(w)
                and fetch_attr(w.target, module).dim() == 1
            ):
                replace(module.graph, n, masked.pubmul_div, x, w, n.args[1], drop=(product,))
                break


def rms_norms(module):
    """One kernel for a normalization of a single token, and one for those of Q and K"""
    graph = module.graph
    if not _decoding(module):
        return
    for n in calls(module):
        if name(n) == "pubmul_div" and name(n.args[0]) == "mul" and name(n.args[0].args[1]) == "invert_sqrt":
            product, weight, divisor = n.args
            x, root = product.args[:2]
            replace(
                graph, n, masked.rmsnorm_nt, x, weight, *root.args[1:3], divisor, drop=(product, root, root.args[0])
            )
    finish(module)
    position = {n: i for i, n in enumerate(graph.nodes)}
    norms = [n for n in calls(module) if name(n) == "rmsnorm_nt"]
    while len(norms) > 1:
        q, k = norms[:2]
        inputs = _ancestors(k, {m for m in graph.nodes if position.get(q, 0) < position.get(m, -1) < position[k]})
        if (
            position[k] - position[q] > 8
            or q.args[2:] != k.args[2:]
            or any(q in m.all_input_nodes for m in (*inputs, k))
        ):
            norms = norms[1:]
            continue
        for m in inputs:
            q.prepend(m)
        with graph.inserting_before(q):
            both = emit(graph, masked.rmsnorm_nt2, *q.args[:2], *k.args[:2], *q.args[2:], like=q)
            new = [emit(graph, operator.getitem, both, i, like=n) for i, n in enumerate((q, k))]
        for old, n in zip((q, k), new):
            old.replace_all_uses_with(n)
            graph.erase_node(old)
        norms = norms[2:]
    finish(module)


def _ancestors(node, among):
    """The nodes in `among` that lead to the node, in the order of the graph"""
    found, todo = set(), [node]
    while todo:
        new = [m for m in todo.pop().all_input_nodes if m in among and m not in found]
        found.update(new)
        todo += new
    return [m for m in node.graph.nodes if m in found]
