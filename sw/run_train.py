#!/usr/bin/env python3
"""Time per training step of ResNet-20 on CIFAR-10: forward pass, backward pass, and update of the parameters."""

import argparse
import time
from statistics import median_high

import torch

from cryptorch.compiler import CompileConfig, compile
from cryptorch.runtime import cuda, rng
from cryptorch.runtime.graph import Graph, MaskedGraph
from cryptorch.train import SGD, export_joint
from networks.cifar10 import training_batches
from networks.resnet20 import ResNet20

SEED = 42  # of the initial weights and the order of the images
LR = 0.02
WEIGHT_SCALE, GRAD_SCALE = 1 << 16, 1 << 22


def cross_entropy(logits, y):
    return -(torch.log_softmax(logits, 1) * y).sum() / len(y)


def masked(net, x, y):
    module, outputs = export_joint(net, cross_entropy, x, y)
    config = CompileConfig(weight_scale=WEIGHT_SCALE, grad_scale=GRAD_SCALE, exp="chain")
    compiled = compile(module, secrets=["x", "y"], config=config)
    sgd = SGD(compiled, outputs, LR, WEIGHT_SCALE)
    start = [t.clone() for t in sgd.state]
    return MaskedGraph(lambda: sgd.step(compiled.module(x, y)), lambda: torch._foreach_copy_(sgd.state, start))


def plaintext(net, x, y):
    net = net.to(memory_format=torch.channels_last)
    sgd = torch.optim.SGD(net.parameters(), lr=LR)
    forward = torch.compile(net, mode="max-autotune-no-cudagraphs")

    def step():
        sgd.zero_grad(set_to_none=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = cross_entropy(forward(x), y)
            loss.backward()
        sgd.step()
        return loss.detach()

    return Graph(step, warmup=5)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("plaintext", *cuda.GENERATORS), required=True)
    p.add_argument("--batch", type=int, choices=[2**i for i in range(3, 8)], default=64)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--seed", type=int, help="fixed seed of the masks, for tests")
    args = p.parse_args()

    torch.backends.cudnn.benchmark = True
    torch.manual_seed(SEED)
    net = ResNet20().cuda().train()
    batches = training_batches(args.steps, args.batch, SEED + 1)
    x, y = (t.clone() for t in batches[0])
    if args.mode == "plaintext":
        x = x.contiguous(memory_format=torch.channels_last)
        graph = plaintext(net, x, y)
    else:
        cuda.configure(args.mode)
        rng.start(args.seed)
        graph = masked(net, x, y)

    times = []
    for step, (images, labels) in enumerate(batches):
        torch.cuda.synchronize()
        start = time.time()
        x.copy_(images)
        y.copy_(labels)
        loss = graph.replay()
        torch.cuda.synchronize()
        times.append(time.time() - start)
        print(f"step {step}  loss {loss.item():.4f}")
    seconds = median_high(times[1:])
    kind, steps = (
        ("plaintext-bf16-compiled", "") if args.mode == "plaintext" else ("masked", f" over {len(times) - 1} steps")
    )
    print(f"  per-step {kind} time: median {seconds:.6f}s{steps} ({args.batch / seconds:.2f} samples/s)")


if __name__ == "__main__":
    main()
