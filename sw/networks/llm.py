"""Llama-3 and Qwen3, with the parameter names of Hugging Face Transformers.

Each call returns the logits of the last position and the new keys and values of each layer.
"""

import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.empty(size)), eps

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_proj, self.up_proj = (nn.Linear(c.hidden_size, c.intermediate_size, bias=False) for _ in range(2))
        self.down_proj = nn.Linear(c.intermediate_size, c.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def _rotate(x, cos, sin):
    half = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., half:], x[..., :half]), -1) * sin


def _repeat(x, times):
    B, heads, S, D = x.shape
    return x[:, :, None, :, :].expand(B, heads, times, S, D).reshape(B, heads * times, S, D)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.head_dim = head_dim(c)
        self.repeat = c.num_attention_heads // c.num_key_value_heads
        outputs = [n * self.head_dim for n in (c.num_attention_heads, c.num_key_value_heads, c.num_key_value_heads)]
        self.q_proj, self.k_proj, self.v_proj = (nn.Linear(c.hidden_size, n, bias=False) for n in outputs)
        self.o_proj = nn.Linear(outputs[0], c.hidden_size, bias=False)
        qwen = c.model_type == "qwen3"
        self.q_norm, self.k_norm = (RMSNorm(self.head_dim, c.rms_norm_eps) if qwen else nn.Identity() for _ in range(2))

    def forward(self, x, mask, cos, sin, cache):
        B, S, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(B, S, -1, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, S, -1, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(B, S, -1, self.head_dim).transpose(1, 2)
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        new = k, v
        if cache:
            k, v = (torch.cat([old, t], 2) for old, t in zip(cache, new))
        k, v = _repeat(k, self.repeat), _repeat(v, self.repeat)
        scores = torch.matmul(q, k.transpose(2, 3)) * self.head_dim**-0.5 + mask
        out = torch.matmul(scores.softmax(-1), v).transpose(1, 2).reshape(B, S, -1)
        return self.o_proj(out), new


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.self_attn, self.mlp = Attention(c), MLP(c)
        self.input_layernorm, self.post_attention_layernorm = (RMSNorm(c.hidden_size, c.rms_norm_eps) for _ in range(2))

    def forward(self, x, mask, cos, sin, cache):
        out, new = self.self_attn(self.input_layernorm(x), mask, cos, sin, cache)
        x = x + out
        return x + self.mlp(self.post_attention_layernorm(x)), new


class LLM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.model = nn.ModuleDict(
            {
                "embed_tokens": nn.Embedding(c.vocab_size, c.hidden_size),
                "layers": nn.ModuleList(Layer(c) for _ in range(c.num_hidden_layers)),
                "norm": RMSNorm(c.hidden_size, c.rms_norm_eps),
            }
        )
        self.lm_head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)

    def forward(self, x, mask, cos, sin, *cache):
        news = []
        for i, layer in enumerate(self.model["layers"]):
            x, new = layer(x, mask, cos, sin, cache[2 * i : 2 * i + 2])
            news += new
        return self.lm_head(self.model["norm"](x)[:, -1:, :]), *news


def head_dim(c):
    return getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads


def load(name):
    """The model in 32-bit floating point, in host memory"""
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(name)
    with torch.device("meta"):
        net = LLM(config)
    net.load_state_dict(AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).state_dict(), assign=True)
    return net.eval().to(torch.float32), config


def rotary(c, positions):
    """cos and sin for each position and each dimension of a head"""
    theta = (getattr(c, "rope_parameters", None) or {}).get("rope_theta") or c.rope_theta
    n = head_dim(c)
    angles = torch.outer(positions.float(), 1.0 / theta ** (torch.arange(0, n, 2, dtype=torch.float32) / n))
    angles = torch.cat((angles, angles), -1)
    return angles.cos(), angles.sin()


def prompt(path, name, tokens):
    """The first tokens of a text file"""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)(path.read_text().splitlines()[0])["input_ids"][:tokens]
