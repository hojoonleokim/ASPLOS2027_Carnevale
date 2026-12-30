"""Masked generation: prompt, generated tokens, and KV cache are shares; the weights are public."""

import time

import torch

from cryptorch.compiler import CompileConfig, compile
from cryptorch.runtime import cuda, rng
from cryptorch.runtime.graph import MaskedGraph
from cryptorch.runtime.protocol import index, limbs
from cryptorch.runtime.protocol.share import reveal
from networks import llm

PAD = -10000.0  # added to the scores of the positions that a token does not see


class Prefill(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, input_ids, real, attn_mask, cos, sin, pad_starts):
        x = torch.ops.cryptorch.embed(input_ids, self.net.model["embed_tokens"].weight, real)
        return self.net(x, attn_mask, cos, sin)


class Decode(Prefill):
    def forward(self, input_ids, attn_mask, cos, sin, *cache):
        x = torch.ops.cryptorch.embed(input_ids, self.net.model["embed_tokens"].weight)
        return self.net(x, attn_mask, cos, sin, *cache)


def _prepare(module):
    """Split the weights into limbs on the GPU and move all other tensors there"""
    for n in module.graph.nodes:
        if n.target is index.embed_masked:
            index.prepare_table(module.get_parameter(n.args[0].target))
        if n.target in (limbs.linear, limbs.linear_residual):
            limbs.prepare(module.get_parameter(n.args[1].target))
    for t in (*module.parameters(), *module.buffers()):
        if t.dim() < 2:
            t.data = t.data.cuda()


class Generator:
    def __init__(self, name, ids, window, capacity, generator, seed, times):
        """ids: the prompt, padded on the left to `window` tokens; capacity: positions of the cache"""
        self.ids, self.window, self.capacity = ids, window, capacity
        cuda.configure(generator, llm=True)
        if generator == "hwfifo" and window == 4096:  # softmax maximum with 32 KB of shared memory, as in the paper
            cuda.set_option("AMAX_HW32K", 1)
        rng.start(seed)
        start = time.time()
        net, self.config = llm.load(name)
        times["hf_load_s"] = round(time.time() - start, 1)

        start = time.time()
        prefill, decode = self._compile(net)
        times["compile_s"] = round(time.time() - start, 1)
        del net
        start = time.time()
        for module in (prefill, decode):
            _prepare(module)
        times["prewarm_s"] = round(time.time() - start, 1)

        with torch.no_grad():
            self.inputs = self._inputs("cuda")
            self.prefill_graph = MaskedGraph(lambda: prefill(*self.inputs))
            _, *new = self.prefill_graph.out
            self.cache = [
                torch.zeros((*k.shape[:2], capacity, k.shape[3]), dtype=torch.int64, device="cuda") for k in new
            ]
            self.token = torch.empty((2, 1), dtype=torch.int64, device="cuda")
            self.position = torch.empty(1, dtype=torch.long, device="cuda")
            self.prefill()
            if cuda.HOPPER and window <= 512 and generator != "aes":
                cuda.set_option("SILU_POLY_TPB", 128)
            self.decode_graph = MaskedGraph(self._decode_step(decode), lambda: self.position.fill_(len(ids)))

    def _inputs(self, device):
        """Tokens, whether they belong to the prompt, causal mask, rotary embedding, and number of padded positions"""
        S, slots = self.window, torch.arange(self.window)
        pad = S - len(self.ids)
        real = (slots >= pad).view(1, S)
        visible = (slots.view(1, S) <= slots.view(S, 1)) & real | torch.eye(S, dtype=torch.bool)
        mask = torch.where(visible, 0.0, PAD).view(1, 1, S, S)
        cos, sin = llm.rotary(self.config, torch.where(real[0], slots - pad, 0))
        ids = torch.tensor([[0] * pad + self.ids])
        return [x.to(device) for x in (ids, real, mask, cos[None, None], sin[None, None], torch.tensor([pad]))]

    def _compile(self, net):
        c, shared = self.config, {}
        options = dict(qkv_concat=2 * self.window <= 512, weight_pack=True)
        secrets, config = ["input_ids", "attn_mask"], CompileConfig(**options)
        prefill = compile(Prefill(net), tuple(self._inputs("cpu")), secrets=secrets, config=config, shared=shared)
        D = llm.head_dim(c)
        caches = [torch.zeros(1, c.num_key_value_heads, self.capacity - 1, D) for _ in range(2 * c.num_hidden_layers)]
        token, mask = torch.zeros(1, 1, dtype=torch.long), torch.zeros(1, 1, 1, self.capacity)
        args = token, mask, torch.zeros(1, 1, 1, D), torch.zeros(1, 1, 1, D), *caches
        names = [f"cache_{i}" for i in range(len(caches))]
        config = CompileConfig(**options, pre_shared_inputs=("input_ids", *names))
        decode = compile(Decode(net), args, secrets=[*secrets, *names], config=config, shared=shared)
        return prefill.module, decode.module

    def _decode_step(self, module):
        C, position = self.capacity, self.position
        cos, sin = (x.cuda() for x in llm.rotary(self.config, torch.arange(C)))
        slots = torch.arange(C, device="cuda").view(1, 1, 1, C)
        zero, pad = torch.tensor(0.0, device="cuda"), torch.tensor(PAD, device="cuda")

        def step():  # the new keys and values are in the last slot until the end of the step
            mask = torch.where((slots < position) | (slots == C - 1), zero, pad)
            rotary = (x.index_select(0, position)[None, None] for x in (cos, sin))
            logits, *new = module(self.token, mask, *rotary, *self.cache)
            for cache, k in zip(self.cache, new):
                cache.index_copy_(2, position, k)
            self.token.copy_(self._argmax(logits))
            position.add_(1)

        return step

    def _argmax(self, logits):
        return index.argmax(logits[:, -1].contiguous(), self.config.vocab_size)

    def clear(self):
        pass

    def prefill(self):
        for old, new in zip(self.inputs, self._inputs("cuda")):
            old.copy_(new)
        logits, *new = self.prefill_graph.replay()
        n = len(self.ids)
        for cache, k in zip(self.cache, new):
            cache.zero_()
            cache[:, :, :n] = k[:, :, self.window - n :]
        self.token.copy_(self._argmax(logits))

    def decode(self, steps):
        """Return the token of the prefill and those of the steps"""
        self.position.fill_(len(self.ids))
        tokens = torch.empty((2, steps + 1), dtype=torch.int64, device="cuda")
        tokens[:, :1].copy_(self.token)
        for t in range(1, steps + 1):
            self.decode_graph.replay()
            tokens[:, t : t + 1].copy_(self.token)
        return torch.remainder(reveal(tokens), self.config.vocab_size).cpu()
