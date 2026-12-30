"""Seeds of the masks: a counter on the host and a key that all CUDA modules share."""

import hashlib
import os

_modules = []
_key = None
_counter = 1


def start(seed=None):
    """Set the key: random, or derived from a seed."""
    global _key
    if seed is None:
        _key = os.urandom(16).hex()
    else:
        _key = hashlib.sha256(b"MaskedML deterministic AES root v1\0" + str(seed).encode()).hexdigest()[:32]
    for m in _modules:
        m._set_rng_root(_key)


def register(module):
    """Give a CUDA module the key, now and after start()"""
    if module not in _modules:
        _modules.append(module)
    if _key is not None:
        module._set_rng_root(_key)
    return module


def next_seed():
    global _counter
    if _key is None:
        start()
    _counter += 1
    return _counter - 1


def tell():
    return _counter


def seek(value):
    """Move the counter. Going back repeats masks."""
    global _counter
    _counter = value
