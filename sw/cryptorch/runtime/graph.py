"""CUDA graphs of a whole forward pass, decode step, or training step."""

import os

import torch

from cryptorch.runtime import rng, seed_buffer

NO_GRAPH = os.environ.get("CARNEVALE_NO_GRAPH") == "1"  # for the NVBit tracer, which does not support CUDA graphs


class Graph:
    """Captures fn() once; replay() runs it again on the same tensors. before() resets the state that fn changes."""

    def __init__(self, fn, before=lambda: None, warmup=3):
        self.fn = fn  # a CUDA graph does not keep the tensors that it reads
        if NO_GRAPH:
            before()
            self.out = fn()
            return
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                before()
                fn()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        before()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = fn()

    def replay(self):
        if NO_GRAPH:
            return self.fn()
        self.graph.replay()
        return self.out


class MaskedGraph(Graph):
    """The same for masked code: each replay draws new masks"""

    def __init__(self, fn, before=lambda: None):
        with torch.no_grad():
            before()
            first = rng.tell()
            fn()
            draws = rng.tell() - first
            before()
            with seed_buffer.use(seed_buffer.Seeds(2 * draws + 64)):
                first = rng.tell()
                fn()
                n = seed_buffer.used()
            if rng.tell() != first or n < draws:
                raise seed_buffer.Coverage("a kernel takes its seed from the host")
            self.seeds = seed_buffer.Seeds(n)

            def reset():
                before()
                self.seeds.refill()

            def body():
                with seed_buffer.use(self.seeds):
                    return fn()

            super().__init__(body, reset)

    def replay(self):
        self.seeds.refill()
        return super().replay()
