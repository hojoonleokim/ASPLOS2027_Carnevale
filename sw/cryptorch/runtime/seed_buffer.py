"""Seeds for the kernels of a CUDA graph.

A graph replays its kernels with the same arguments. They therefore read their seeds from a buffer on the GPU,
which gets new seeds before each replay.
"""

import contextlib

import torch

from cryptorch.runtime import rng


class Coverage(Exception):
    """A kernel would use the same masks in each replay"""


class Seeds:
    """n seeds on the GPU"""

    def __init__(self, n):
        self.n, self.first = n, rng.tell()
        rng.seek(self.first + n)
        # two more at the end: some kernels also load the seeds of a truncation that they do not execute
        self.data = torch.arange(self.first, self.first + n + 2, device="cuda")

    def refill(self):
        """The next n seeds of the counter"""
        first = rng.tell()
        rng.seek(first + self.n)
        self.data.add_(first - self.first)
        self.first = first


_seeds, _used = None, 0


@contextlib.contextmanager
def use(seeds):
    """The kernels take their seeds from this buffer instead of the host"""
    global _seeds, _used
    _seeds, _used = seeds, 0
    try:
        yield
    finally:
        _seeds = None


def used():
    return _used


def take_block(k):
    """(buffer, index) of the next k seeds, None without a buffer"""
    global _used
    if _seeds is None:
        return None
    if _used + k > _seeds.n:
        raise Coverage(f"the graph needs more than {_seeds.n} seeds")
    _used += k
    return _seeds.data, _used - k
