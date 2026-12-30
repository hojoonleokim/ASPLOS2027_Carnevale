"""Applies the rewrites to a graph and follows the secret values."""

import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx.immutable_collections import immutable_list
from torch.fx.passes.shape_prop import ShapeProp

from cryptorch.compiler.export import export
from cryptorch.compiler.graph import calls


def _values(module):
    """An interpreter that holds the (fake) value of each node"""
    inputs = [n.meta["val"] for n in module.graph.nodes if n.op == "placeholder"]
    prop = ShapeProp(module, fake_mode=next((x.fake_mode for x in inputs if isinstance(x, FakeTensor)), None))
    prop.garbage_collect_values = False
    prop.propagate(*inputs)
    return prop


def _plain(x):
    return tuple(x) if isinstance(x, immutable_list) else x


def _signature(x):
    if isinstance(x, torch.Tensor):
        return tuple(x.shape), x.dtype, tuple(x.stride()), str(x.device), x.requires_grad
    return type(x).__name__, x


def _replace(module, node, graph):
    """Put a copy of the graph in place of the node, before its first user"""
    inputs = [x for a in node.args for x in (a if isinstance(a, (list, tuple)) else [a])]
    mapped = dict(zip((n for n in graph.nodes if n.op == "placeholder"), inputs))
    first_user = next(n for n in module.graph.nodes if n in node.users)
    with module.graph.inserting_before(first_user):
        (new,) = module.graph.graph_copy(graph, mapped)
    node.replace_all_uses_with(new)
    module.graph.erase_node(node)


def rewrite(module, library):
    """Apply the rewrites until none matches"""
    prop, graphs, changed = _values(module), {}, True
    while changed:
        changed = False
        for r in library:
            nodes = [n for n in calls(module) if n.target in r.targets and r.applies(n)]
            if not nodes:
                continue
            changed, todo = True, []
            for n in nodes:
                if any(x not in prop.env for x in (n, *n.all_input_nodes)):
                    prop = _values(module)
                args = tuple(_plain(a) for a in prop.fetch_args_kwargs_from_env(n)[0])
                key = (r, *(_signature(a) for a in args))
                if key not in graphs:
                    graphs[key] = export(r, args).graph
                todo.append((n, graphs[key]))
            for n, graph in todo:
                _replace(module, n, graph)
            module.graph.lint()
            module.recompile()
            propagate_secret(module)


def mark_secret(module, names):
    """A value is secret if a party does not know it; the inputs in `names` belong to party 0"""
    for n in module.graph.nodes:
        if n.name in names:
            n.meta["owner"] = [True, False]
    propagate_secret(module)


def propagate_secret(module):
    for n in module.graph.nodes:
        if n.op in ("placeholder", "get_attr"):
            n.meta.setdefault("owner", [True, True])
        else:
            n.meta["owner"] = [all(x.meta["owner"][i] for x in n.all_input_nodes) for i in range(2)]
