"""The training graph: gradients of convolutions and batch normalization, and the merged kernels of a step."""

import operator
from itertools import product

import torch

from cryptorch.compiler.graph import aten, calls, emit, finish, is_call, is_masked, is_secret, masked, name
from cryptorch.compiler.graph import only_user, replace, scale_of, shape

VIEWS = ("unsqueeze", "view", "reshape", "expand", "_unsafe_view")


def expand_convolution(module):
    for n in calls(module):
        if name(n) in ("mul", "add"):
            _broadcast_parameter(module.graph, n)
    for n in calls(module):
        if name(n) == "convolution_backward":
            _expand_backward(module.graph, n)
    finish(module)


def _broadcast_parameter(graph, node):
    """gamma and beta of a batch normalization"""
    for i, x in enumerate(node.args[:2]):
        other, source = node.args[1 - i], x
        if not is_secret(x) or not is_secret(other) or len(shape(other) or ()) != 4:
            continue
        while name(source) in VIEWS:
            source = source.args[0]
        if source is x or source.op != "get_attr":
            continue
        if scale_of(source) == -1:
            source.meta["encoding_scale"] = scale_of(x)
        with graph.inserting_before(node):
            view = emit(graph, masked.reshape_shared, source, list(shape(x)), like=x)
            view = emit(graph, masked.share_broadcast, view, other, like=x, same_shape=False)
        node.args = tuple(view if k == i else a for k, a in enumerate(node.args))
        return


def _expand_backward(graph, node):
    grad, x, weight, _, stride, padding = node.args[:6]
    stride, padding, kernel = list(stride), list(padding), list(shape(weight)[2:])
    outputs = {u.args[1]: u for u in node.users}
    with graph.inserting_before(node):
        if 1 in outputs and node.args[10][1]:
            strided = [] if stride == [1, 1] else [stride, kernel]
            g = emit(
                graph,
                masked.conv2d_wgrad,
                x,
                grad,
                padding,
                *strided,
                like=outputs[1],
                scale=scale_of(x) * scale_of(grad),
            )
            outputs[1].replace_all_uses_with(
                emit(graph, masked.div, g, scale_of(x), like=outputs[1], scale=scale_of(grad))
            )
        if 0 in outputs and node.args[10][0]:
            g = _data_gradient(graph, grad, weight, stride, padding, kernel, outputs[0])
            outputs[0].replace_all_uses_with(g)
    for n in (*outputs.values(), node):
        graph.erase_node(n)


def _data_gradient(graph, grad, weight, stride, padding, kernel, like):
    """A convolution with the flipped weights; with stride 2, one convolution for each phase of the input"""
    call = lambda target, *args, like=like: emit(graph, target, *args, like=like, same_shape=like is not weight)
    weight = call(masked.permute_shared, weight, [1, 0, 2, 3], like=weight)

    def convolve(g, w, pad, size):
        c = call(aten.conv2d.default, g, w, None, [1, 1], pad)
        c.meta["flip_hw"] = max(size) > 1
        return c

    if stride == [1, 1]:
        return convolve(grad, weight, [k - 1 - p for k, p in zip(kernel, padding)], kernel)
    channels, *size = shape(like)[1:]
    phases = [[_phase(a, k, p, s) for a in (0, 1)] for k, p, s in zip(kernel, padding, size)]
    parts = []
    for row, column in product(*phases):
        if row[1] and column[1]:
            w, g = weight, grad
            for dim, (first, taps, _, _) in ((2, row), (3, column)):
                w = call(aten.slice.Tensor, w, dim, first, first + 2 * taps - 1, 2, like=weight)
            if any(pads := [*column[2:], *row[2:]]):
                g = call(aten.constant_pad_nd.default, grad, pads)
            parts.append(convolve(g, w, [0, 0], (row[1], column[1])))
    if len(parts) == 1:
        return call(masked.dilate2d, parts[0], [2, 2], [1, 1])
    rows = [call(aten.stack.default, parts[i : i + 2], 4) for i in (0, 2)]
    return call(aten.reshape.default, call(aten.stack.default, rows, 3), [-1, channels, *size])


def _phase(a, kernel, padding, size):
    """The taps of the kernel for the inputs a, a + 2, ...: first tap, number of taps, padding on both sides"""
    first = (a + padding) % 2
    taps = max(0, (kernel - first + 1) // 2)
    offset = (a + padding) // 2 - (taps - 1)
    outputs = (size + 2 * padding - kernel) // 2 + 1
    return first, taps, max(0, -offset), max(0, offset + (size - a + 1) // 2 + taps - 1 - outputs)


def expand_batch_norm(module):
    graph = module.graph
    for n in calls(module):
        if name(n) != "var_mean":
            continue
        x, dims = n.args[:2]
        with graph.inserting_before(n):
            stats = emit(graph, masked.batch_stats, x, list(dims), scale_of(x), like=x, same_shape=False)
            mean, var = (emit(graph, aten.slice.Tensor, stats, 0, i, i + 2, like=x, same_shape=False) for i in (0, 2))
        for s in (stats, mean, var):
            s.meta["share_reduced"] = True
        for u in list(n.users):
            u.replace_all_uses_with(mean if u.args[1] else var)
            graph.erase_node(u)
        graph.erase_node(n)
    finish(module)


def reduce_statistics(module):
    """A sum over the batch has one row for each share; repeat it where it meets a value with a batch"""
    graph = module.graph
    secret = lambda n: [a for a in n.args if is_secret(a)]
    reduced = lambda a: a.meta.get("share_reduced")
    for n in calls(module):
        if not reduced(n) and secret(n) and all(map(reduced, secret(n))):
            n.meta["share_reduced"] = True
    for n in calls(module):
        if name(n) == "unsqueeze" and n.args[1] == 0 and reduced(n.args[0]):
            n.replace_all_uses_with(n.args[0])
            graph.erase_node(n)
    for n in calls(module):
        rows = [a for a in secret(n) if reduced(a)]
        full = [a for a in secret(n) if not reduced(a)]
        if name(n) == "share_broadcast" or not rows or not full:
            continue
        batch = [a for a in full if a.op != "get_attr"]
        new = {}
        with graph.inserting_before(n):
            for a in rows if batch else full:
                new[a] = (
                    emit(graph, masked.share_broadcast, a, batch[0], like=a, same_shape=False)
                    if batch
                    else emit(graph, masked.reshape_shared, a, list(shape(a)), like=a)
                )
        if not batch:
            for a in (n, *new.values()):
                a.meta["share_reduced"] = True
        n.args = tuple(new.get(a, a) if isinstance(a, torch.fx.Node) else a for a in n.args)
    finish(module)


def defer_divisions(module):
    """The optimizer divides the gradients of the weights"""
    for n in calls(module):
        if (
            n.target is masked.div
            and only_user(n)
            and only_user(n).op == "output"
            and name(n.args[0]) in ("conv2d_wgrad", "matmul_wgrad")
        ):
            gradient, divisor = n.args
            gradient.meta["encoding_scale"] = scale_of(n) * divisor
            n.replace_all_uses_with(gradient)
            module.graph.erase_node(n)


def relu_masks(module):
    """The backward pass takes the sign of each ReLU input from the forward pass"""
    graph = module.graph
    for sign in calls(module):  # 0 - relu(x) < 0
        if name(sign) != "ltz" or name(sign.args[0]) != "rsubScalar" or sign.args[0].args[1] != 0:
            continue
        relu = sign.args[0].args[0]
        while name(relu) == "alias":
            relu = relu.args[0]
        with graph.inserting_before(relu):
            both = emit(graph, masked.relu_wmask, *relu.args, like=relu)
            value, mask = (emit(graph, operator.getitem, both, i, like=n) for i, n in enumerate((relu, sign)))
        relu.replace_all_uses_with(value)
        sign.replace_all_uses_with(mask)
        graph.erase_node(sign)
        graph.erase_node(relu)
    finish(module)


def relu_gradients(module):
    """g + (0 - g) * (1 - mask) -> g * mask"""
    for n in calls(module):
        if name(n) not in ("add", "addTensorShared") or name(n.args[1]) != "mul" or only_user(n.args[1]) is not n:
            continue
        g, (rest, inverse) = n.args[0], n.args[1].args[:2]
        if name(rest) == "rsubTensor" and rest.args[0] is g and name(inverse) == "rsubScalar":
            replace(module.graph, n, masked.mul, g, inverse.args[0], drop=(n.args[1], rest, inverse))
    finish(module)


def normalizations(module):
    """(x - mean) * factor"""
    graph = module.graph
    for n in calls(module):
        if name(n) != "mul" or not is_masked(n):
            continue
        for i, x in enumerate(n.args[:2]):
            if not is_call(x, aten.sub.Tensor) or name(x.args[1]) != "share_broadcast":
                continue
            factor, others = n.args[1 - i], [u for u in x.users if u is not n]
            if i == 1 and name(factor) != "share_broadcast" or any(name(u) != "share_broadcast" for u in others):
                continue
            for u in others:
                u.replace_input_with(x, x.args[0])
            replace(graph, n, masked.mul_sub, *x.args, factor, *(n.args[2:] or (1,)), drop=(x,))
            break
    finish(module)


def batch_norm(module):
    """One kernel for the forward and one for the backward pass, each together with the ReLU next to it"""
    graph = module.graph
    for n in calls(module):
        if name(n) == "mul" and is_masked(n) and is_call(n.args[1], aten.sub.Tensor) and only_user(n.args[1]):
            _backward_pass(graph, n)
    for n in calls(module):
        if name(n) == "batch_stats":
            _forward_pass(graph, n)
    finish(module)
    for n in calls(module):
        if name(n) == "relu_wmask" and name(n.args[0]) == "bn_fwd_apply":
            bn, (residual,) = n.args[0], n.args[1:] or (None,)
            replace(graph, n, masked.bn_fwd_apply_relu_wmask, *bn.args[:5], residual, bn.args[5], drop=(bn,))
        elif name(n) == "bn_bwd" and name(n.args[0]) == "mul":
            relu = n.args[0]
            fused = replace(graph, n, masked.bn_bwd_relu, *relu.args[:2], *n.args[1:])
            if relu.users:
                with graph.inserting_after(fused):
                    relu.replace_all_uses_with(emit(graph, operator.getitem, fused, 3, like=relu))
    finish(module)


def _user(node, op, *args):
    """The user of a node that is a call of this operator with these arguments after the node"""
    return next(u for u in node.users if name(u) == op and u.args[0] is node and tuple(u.args[1:])[: len(args)] == args)


def _follow(node, steps):
    for _ in range(steps):
        node = only_user(node)
    return node


def _source(node, steps):
    for _ in range(steps):
        node = node.args[0]
    return node


def _backward_pass(graph, dot):
    """dot = g * (x - mean), the first product of the gradient of a batch normalization"""
    g, centered, scale = dot.args
    x, mean = centered.args
    total = _follow(_user(dot, "slice"), 3)  # sum over the batch
    average, grad_gamma = (
        next(u for u in total.users if name(u) == "mul" and is_masked(u) == m) for m in (False, True)
    )
    rho = grad_gamma.args[1]
    division = only_user(average)
    projected = _follow(division, 6)  # g - (x - mean) * average * rho^2
    grad_x = _user(projected, "mul_sub")
    factor = grad_x.args[2]
    while name(factor) == "unsqueeze":
        factor = factor.args[0]
    gamma = next(a for a in factor.args[:2] if a is not rho)
    grad_beta = _source(grad_x.args[1], 5)
    if name(gamma) == "reshape_shared":
        gamma = gamma.args[0]
    with graph.inserting_before(dot):
        factors = average.args[1], division.args[1], scale
        bn = emit(graph, masked.bn_bwd, g, x, _source(mean, 3), rho, gamma, *factors, like=grad_x)
        new = [emit(graph, operator.getitem, bn, i, like=n) for i, n in enumerate((grad_x, grad_beta, grad_gamma))]
    for old, n in zip((grad_x, grad_gamma, grad_beta), (new[0], new[2], new[1])):
        old.replace_all_uses_with(n)


def _forward_pass(graph, stats):
    x, _, scale = stats.args
    mean, var = (_user(stats, "slice", 0, i, i + 2) for i in (0, 2))
    shifted = _user(var, "addScalar")
    rho = only_user(shifted)
    unbiased = _follow(_user(var, "squeeze"), 1)
    new_var = _follow(unbiased, 2)
    new_mean = _user(_user(mean, "squeeze"), "mul")
    running = []
    for n in (new_mean, new_var):  # c_new * new + c_old * old
        total = _follow(n, 3)
        old = _source(total.args[1], 1)
        running.append((total, *old.args[:2]))
    (mean_out, old_mean, c_old), (var_out, old_var, _) = running
    centered = only_user(_user(mean, "share_broadcast"))
    scaled = _user(centered, "mul")
    out = _user(scaled, "addTensorShared")
    gamma, beta = _source(scaled.args[1], 2), _source(out.args[1], 2)
    with graph.inserting_before(stats):
        factors = new_var.args[1], c_old, unbiased.args[1], shifted.args[1]
        new = emit(graph, masked.bn_fwd_stats, x, scale, old_mean, old_var, *factors, like=stats)
        outputs = enumerate((stats, mean_out, var_out))
        rows, mean_new, var_new = (emit(graph, operator.getitem, new, i, like=n) for i, n in outputs)
        shifted_var = emit(graph, aten.slice.Tensor, rows, 0, 2, 4, like=shifted)
    mean.args = (rows, 0, 0, 2)
    rho.replace_input_with(shifted, shifted_var)
    mean_out.replace_all_uses_with(mean_new)
    var_out.replace_all_uses_with(var_new)
    with graph.inserting_before(centered):
        out.replace_all_uses_with(emit(graph, masked.bn_fwd_apply, x, mean, rho, gamma, beta, scale, like=out))
