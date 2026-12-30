#!/usr/bin/env python3
"""Latency and accuracy of ResNet-20 on the test set of CIFAR-10."""

import argparse

import torch

from cryptorch.compiler import compile
from cryptorch.runtime import cuda, rng
from cryptorch.runtime.graph import Graph, MaskedGraph
from cryptorch.runtime.protocol.index import argmax_head
from cryptorch.runtime.protocol.share import reveal
from networks.cifar10 import CHECKPOINT, test_batches
from networks.resnet20 import ResNet20

WARMUP = 11  # batches that are not timed


def masked(net, x, y):
    module = compile(net, (x,), secrets=["x"]).module
    graph = MaskedGraph(lambda: argmax_head(module(x).reshape(2 * len(y), -1), y, 0, 5))

    def run(images, labels):
        x.copy_(images)
        y.copy_(labels)
        return graph.replay()

    def hits(shares, labels):
        best, top5 = reveal(shares).T
        return best == labels, top5

    return run, hits


def plaintext(net, x):
    torch._inductor.config.freezing = True
    net = torch.compile(net, mode="max-autotune-no-cudagraphs")

    def forward():
        logits = net(x)
        return logits.argmax(1), logits.topk(5)[1]

    graph = Graph(forward)

    def run(images, labels):
        x.copy_(images)
        return graph.replay()

    def hits(out, labels):
        best, top5 = out
        return best == labels, (top5 == labels[:, None]).any(1)

    return run, hits


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("plaintext", *cuda.GENERATORS), required=True)
    p.add_argument("--batch", type=int, choices=[2**i for i in range(9)], default=1)
    p.add_argument("--images", type=int, default=9984)
    p.add_argument("--seconds", type=float, default=2, help="repeat the test set until this time is measured")
    p.add_argument("--seed", type=int, help="fixed seed of the masks, for tests")
    args = p.parse_args()

    net = ResNet20().cuda().eval()
    net.load_state_dict(torch.load(CHECKPOINT))
    if args.mode == "plaintext":
        net = net.to(torch.bfloat16, memory_format=torch.channels_last)
    batches = [(x.to("cuda", net.fc.weight.dtype), y.cuda()) for x, y in test_batches(args.images, args.batch)]
    x, y = batches[0]
    if args.mode == "plaintext":
        run, hits = plaintext(net, x.to(memory_format=torch.channels_last).clone(memory_format=torch.preserve_format))
    else:
        cuda.configure(args.mode)
        rng.start(args.seed)
        run, hits = masked(net, x.clone(), y.clone())

    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    seconds, count, correct = 0.0, 0, torch.zeros(2, dtype=torch.int64, device="cuda")
    while seconds < args.seconds:
        for x, y in batches:
            start.record()
            out = run(x, y)
            end.record()
            torch.cuda.synchronize()
            correct += torch.stack([h.sum() for h in hits(out, y)])
            count += 1
            if count > WARMUP:
                seconds += start.elapsed_time(end) / 1000
    samples = (count - WARMUP) * args.batch
    acc, acc5 = (correct / (count * args.batch)).tolist()
    print(f"acc {acc}, acc5 {acc5}")
    print(f"time {seconds}, samples {samples}, samples/s: {samples / seconds}")


if __name__ == "__main__":
    main()
