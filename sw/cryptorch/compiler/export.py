"""torch.export without its input checks."""

import torch


def export(model, args):
    return strip_guards(torch.export.export(model, args=args).module())


def strip_guards(module):
    module._forward_pre_hooks.clear()
    for node in list(module.graph.nodes):
        if node.op == "call_module" and node.target == "_guards_fn":
            module.graph.erase_node(node)
    if hasattr(module, "_guards_fn"):
        del module._guards_fn
    module.graph.lint()
    module.recompile()
    return module
