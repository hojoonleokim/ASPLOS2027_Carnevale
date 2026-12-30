"""BERT for the classification of sentences, with the parameter names of Hugging Face Transformers."""

import json
import math
from types import SimpleNamespace

import torch
from safetensors.torch import load_file
from torch import nn


def _norm(c):
    return nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)


class Embeddings(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.word_embeddings = nn.Embedding(c.vocab_size, c.hidden_size, padding_idx=c.pad_token_id)
        self.position_embeddings = nn.Embedding(c.max_position_embeddings, c.hidden_size)
        self.token_type_embeddings = nn.Embedding(c.type_vocab_size, c.hidden_size)
        self.LayerNorm = _norm(c)

    def forward(self, words, types, positions):
        return self.LayerNorm(words + self.token_type_embeddings(types) + self.position_embeddings(positions))


class SelfAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads = c.num_attention_heads
        self.query, self.key, self.value = (nn.Linear(c.hidden_size, c.hidden_size) for _ in range(3))

    def forward(self, x, mask):
        B, S, H = x.shape
        split = lambda y: y.view(B, S, self.heads, H // self.heads).permute(0, 2, 1, 3)
        q, k, v = split(self.query(x)), split(self.key(x)), split(self.value(x))
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(H // self.heads) + mask
        return torch.matmul(scores.softmax(-1), v).permute(0, 2, 1, 3).contiguous().view(B, S, H)


class Output(nn.Module):
    def __init__(self, c, inputs):
        super().__init__()
        self.dense = nn.Linear(inputs, c.hidden_size)
        self.LayerNorm = _norm(c)

    def forward(self, x, residual):
        return self.LayerNorm(self.dense(x) + residual)


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attention = nn.ModuleDict({"self": SelfAttention(c), "output": Output(c, c.hidden_size)})
        self.intermediate = nn.ModuleDict({"dense": nn.Linear(c.hidden_size, c.intermediate_size)})
        self.output = Output(c, c.intermediate_size)

    def forward(self, x, mask):
        x = self.attention["output"](self.attention["self"](x, mask), x)
        return self.output(nn.functional.gelu(self.intermediate["dense"](x)), x)


class Bert(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embeddings = Embeddings(c)
        self.encoder = nn.ModuleDict({"layer": nn.ModuleList(Layer(c) for _ in range(c.num_hidden_layers))})
        self.pooler = nn.ModuleDict({"dense": nn.Linear(c.hidden_size, c.hidden_size)})

    def forward(self, x, mask):
        for layer in self.encoder["layer"]:
            x = layer(x, mask)
        return self.pooler["dense"](x[:, 0]).tanh()


class Classifier(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.bert = Bert(c)
        self.classifier = nn.Linear(c.hidden_size, 2)

    def forward(self, x, mask):
        return self.classifier(self.bert(x, mask))


def load(folder):
    """The fine-tuned model of a folder and its padding token"""
    config = SimpleNamespace(**json.loads((folder / "config.json").read_text()))
    net = Classifier(config)
    weights = load_file(folder / "model.safetensors")
    new_name = lambda k: k.replace("Norm.gamma", "Norm.weight").replace("Norm.beta", "Norm.bias")
    net.load_state_dict({new_name(k): w for k, w in weights.items()})
    return net.cuda().eval(), config.pad_token_id


def sst2(folder, sentences, batch):
    """Batches of the first sentences of the validation set: token numbers, token types, 1 for real tokens, labels"""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    data = load_dataset("nyu-mll/glue", "sst2", split=f"validation[:{sentences}]")
    tokenizer, options = (
        AutoTokenizer.from_pretrained(folder),
        dict(padding="max_length", max_length=128, truncation=True),
    )
    t = tokenizer(data["sentence"][:], return_tensors="pt", **options)
    columns = t.input_ids, t.token_type_ids, t.attention_mask, torch.tensor(data["label"][:])
    columns = [x.cuda().split(batch) for x in columns]
    return [b for b in zip(*columns) if len(b[0]) == batch]
