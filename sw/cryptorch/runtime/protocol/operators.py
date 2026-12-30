"""Our operators: torch.ops.cryptorch.<name> in an exported graph, plain functions in a compiled module."""

import torch

OPERATORS = {}
_library = torch.library.Library("cryptorch", "FRAGMENT")


def operator(name, mutates=()):
    def register(fn):
        torch.library.custom_op(f"cryptorch::{name}", fn, mutates_args=set(mutates))
        OPERATORS[name] = fn
        return fn

    return register


def fake(*names):
    """The shape of the result, for operators that the compiler inserts before it lowers the graph"""

    def register(fn):
        for name in names:
            torch.library.register_fake(f"cryptorch::{name}", fn)
        return fn

    return register


def declare(*schemas):
    """Operators that the compiler always merges into others"""
    for schema in schemas:
        _library.define(schema)
