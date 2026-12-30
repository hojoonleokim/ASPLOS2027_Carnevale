#!/usr/bin/env python3
"""Latency and accuracy of BERT-Base on the validation set of SST-2 (sentences padded to 128 tokens)."""

import argparse
from itertools import cycle
from pathlib import Path

import torch

from cryptorch.compiler import CompileConfig, compile
from cryptorch.runtime import cuda, rng
from cryptorch.runtime.graph import Graph, MaskedGraph
from cryptorch.runtime.protocol.index import argmax
from cryptorch.runtime.protocol.share import reveal
from networks import bert

CHECKPOINT = Path(__file__).parent / "models/bert_base_sst2"
PAD = -48.0  # added to the scores of padded positions


class SecretTokens(torch.nn.Module):
    def __init__(self, net, pad_id):
        super().__init__()
        self.net, self.pad_id = net, pad_id

    def forward(self, input_ids, types, positions, mask, real):
        e = self.net.bert.embeddings
        words = torch.ops.cryptorch.embed(input_ids, e.word_embeddings.weight, real, self.pad_id)
        return self.net(e(words, types, positions), mask)


def masked(net, pad_id, ids, types, positions, mask, real):
    inputs = ids, types, positions, mask, real
    config = CompileConfig(softmax_iters=3, qkv_concat=True)
    module = compile(SecretTokens(net, pad_id), inputs, secrets=["input_ids", "mask"], config=config).module
    return MaskedGraph(lambda: argmax(module(*inputs).contiguous(), 0)), lambda shares: reveal(shares).view(-1)


def plaintext(net, ids, types, positions, mask, real):
    torch._inductor.config.freezing = True
    encoder, e = torch.compile(net, mode="max-autotune-no-cudagraphs"), net.bert.embeddings
    return Graph(lambda: encoder(e(e.word_embeddings(ids), types, positions), mask).argmax(-1)), lambda out: out


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("plaintext", *cuda.GENERATORS), required=True)
    p.add_argument("--batch", type=int, choices=[2**i for i in range(7)], default=1)
    p.add_argument("--sentences", type=int, default=832)
    p.add_argument("--seconds", type=float, default=2, help="repeat the sentences until this time is measured")
    p.add_argument("--seed", type=int, help="fixed seed of the masks, for tests")
    args = p.parse_args()

    net, pad_id = bert.load(CHECKPOINT)
    if args.mode == "plaintext":
        net = net.to(torch.bfloat16)
    else:
        cuda.configure(args.mode)
        rng.start(args.seed)
    dtype = net.classifier.weight.dtype
    batches = []
    for ids, types, real, y in bert.sst2(CHECKPOINT, args.sentences, args.batch):
        batches.append((ids, types, ((1.0 - real[:, None, None]) * PAD).to(dtype), real, y))
    ids, types, mask, real = inputs = [x.clone() for x in batches[0][:4]]
    tensors = ids, types, torch.arange(128, device="cuda")[None], mask, real
    graph, labels = plaintext(net, *tensors) if args.mode == "plaintext" else masked(net, pad_id, *tensors)

    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    seconds, count, correct = 0.0, 0, 0
    for *batch, y in cycle(batches):
        start.record()
        for x, new in zip(inputs, batch):
            x.copy_(new)
        out = graph.replay()
        end.record()
        torch.cuda.synchronize()
        if count < len(batches):
            correct += (labels(out) == y).sum().item()
        if count:  # the first batch is not timed
            seconds += start.elapsed_time(end) / 1000
        count += 1
        if count >= len(batches) and seconds >= args.seconds:
            break
    result = {"accuracy": correct / (len(batches) * args.batch)}
    print(f"{result}, Elapsed time: {seconds}s / {count - 1} ({seconds / (count - 1)}s/iter)")


if __name__ == "__main__":
    main()
