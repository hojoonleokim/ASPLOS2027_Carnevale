"""Plaintext generation: models of Hugging Face Transformers with FlashAttention-2, compiled, as CUDA graphs."""

import gc
import time
from typing import Optional

import flash_attn
import torch
from torch import Tensor
from transformers import AutoModelForCausalLM, StaticCache
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from cryptorch.runtime.graph import Graph

NAME = "causal_attention"  # Transformers checks names with "flash"


@torch.library.custom_op(f"plaintext::{NAME}", mutates_args=())
def _attention(q: Tensor, k: Tensor, v: Tensor, scale: float, length: Optional[Tensor]) -> Tensor:
    """With a length, k and v are a cache with this number of valid positions"""
    q, k, v = (t if t.stride(-1) == 1 else t.contiguous() for t in (q, k, v))
    if length is None:
        return flash_attn.flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=scale, causal=True)
    return flash_attn.flash_attn_with_kvcache(q, k, v, cache_seqlens=length, softmax_scale=scale, causal=True)


@_attention.register_fake
def _(q, k, v, scale, length):
    return torch.empty_like(q)


_valid = {"length": None}  # of the cache, during a decode step


def _attention_function(module, query, key, value, attention_mask, scaling=None, **options):
    n = query.shape[2]
    q, k, v = (t.transpose(1, 2) for t in (query, key, value))
    if n > 1:
        k, v = k[:, :n], v[:, :n]
    return getattr(torch.ops.plaintext, NAME)(
        q.contiguous(), k, v, float(scaling), _valid["length"] if n == 1 else None
    ), None


ALL_ATTENTION_FUNCTIONS.register(NAME, _attention_function)
ALL_MASK_ATTENTION_FUNCTIONS.register(NAME, lambda *args, **options: None)


def _freezing(net):
    """Constant folding stores another copy of the weights for each compiled function: (prefill, decode)"""
    weights, free = sum(p.numel() * p.element_size() for p in net.parameters()), torch.cuda.mem_get_info()[0]
    return 2 * weights + (4 << 30) < free, weights + (2 << 30) < free


class Generator:
    def __init__(self, name, ids, capacity, times):
        """ids: the prompt; capacity: positions of the cache"""
        self.S, self.ids = len(ids), torch.tensor([ids], device="cuda")
        start = time.time()
        net = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="sdpa").eval().cuda()
        net.set_attn_implementation(NAME)
        times["hf_load_s"] = round(time.time() - start, 1)
        start = time.time()
        gc.collect()
        torch.cuda.empty_cache()
        freeze_prefill, freeze_decode = _freezing(net)
        self.cache = StaticCache(config=net.config, max_cache_len=capacity)
        self.prompt, positions = self.ids.clone(), torch.arange(self.S, device="cuda")
        self.token = torch.empty((1, 1), dtype=torch.long, device="cuda")
        self.position = torch.empty(1, dtype=torch.long, device="cuda")
        self.length = torch.empty(1, dtype=torch.int32, device="cuda")

        def forward(tokens, positions, length):
            _valid["length"] = length
            out = net(
                input_ids=tokens,
                attention_mask=None,
                past_key_values=self.cache,
                cache_position=positions,
                use_cache=True,
                logits_to_keep=1,
            )
            _valid["length"] = None
            return out.logits[:, -1, :].argmax(-1, keepdim=True)

        with torch.no_grad():
            forward(self.prompt, positions, None)  # allocates the cache
            torch._inductor.config.freezing = freeze_prefill
            prefill = torch.compile(forward)
            self.prefill_graph = Graph(lambda: prefill(self.prompt, positions, None), self.clear)
            self.prefill()
            torch._inductor.config.freezing = freeze_decode
            decode = torch.compile(lambda *inputs: forward(*inputs))

            def step():
                self.token.copy_(decode(self.token, self.position, self.length))
                self.position.add_(1)
                self.length.add_(1)

            self.decode_graph = Graph(step, self._start_decode)
        times["compile_s"] = round(time.time() - start, 1)

    def _set_length(self, n):
        for part in (self.cache, *self.cache.layers):
            for counter in ("cumulative_length", "_seen_tokens"):
                if hasattr(part, counter):
                    getattr(part, counter).fill_(n)

    def clear(self):
        for layer in self.cache.layers:
            layer.keys.zero_()
            layer.values.zero_()
        self._set_length(0)

    def _start_decode(self):
        self.position.fill_(self.S)
        self.length.fill_(self.S + 1)
        self._set_length(self.S)

    def prefill(self):
        self.prompt.copy_(self.ids)
        self.token.copy_(self.prefill_graph.replay())
        self._start_decode()

    def decode(self, steps):
        """Return the token of the prefill and those of the steps"""
        tokens = torch.empty((1, steps + 1), dtype=torch.long, device="cuda")
        tokens[:, :1].copy_(self.token)
        for t in range(1, steps + 1):
            self.decode_graph.replay()
            tokens[:, t : t + 1].copy_(self.token)
        return tokens
