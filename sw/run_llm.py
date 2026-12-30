#!/usr/bin/env python3
"""Latency of the prefill of a prompt and of the decode steps of an LLM."""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402

from cryptorch.runtime.cuda import GENERATORS  # noqa: E402
from networks import llm  # noqa: E402

PROMPT = Path(__file__).parent / "prompts/long_en.txt"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="name on Hugging Face")
    p.add_argument("--mode", choices=("plaintext", *GENERATORS), required=True)
    p.add_argument(
        "--seq-len", type=int, choices=[2**i for i in range(7, 13)], default=128, help="tokens of the prompt"
    )
    p.add_argument("--steps", type=int, default=64, help="decode steps")
    p.add_argument("--repeats", type=int, default=3, help="timed generations, after one that is not timed")
    p.add_argument("--seed", type=int, help="fixed seed of the masks, for tests")
    p.add_argument("--json", type=Path, help="write the result to this file")
    args = p.parse_args()

    ids = llm.prompt(PROMPT, args.model, args.seq_len)
    capacity = (args.seq_len + args.steps + 31) // 32 * 32
    window = {"prefill_window_tokens": [args.seq_len], "real_tokens": [len(ids)]}
    window.update(padding_tokens=[args.seq_len - len(ids)], decode_cache_span=capacity)
    print("PROMPT_TOKENS:", json.dumps(window), flush=True)
    timing, runs = {}, []
    if args.mode == "plaintext":
        from networks.plaintext_llm import Generator

        generator = Generator(args.model, ids, capacity, timing)
    else:
        from networks.masked_llm import Generator

        generator = Generator(args.model, ids, args.seq_len, capacity, args.mode, args.seed, timing)

    for _ in range(args.repeats + 1):
        generator.clear()
        torch.cuda.synchronize()
        times = [time.perf_counter()]
        generator.prefill()
        torch.cuda.synchronize()
        times.append(time.perf_counter())
        tokens = generator.decode(args.steps)
        torch.cuda.synchronize()
        times.append(time.perf_counter())
        prefill, decode = times[1] - times[0], times[2] - times[1]
        runs.append({"pf_wall_s": prefill, "dec_wall_s": decode})
        speed = f"{decode / args.steps:.3f}s/step, {args.steps / decode:.3f} tok/s aggregate"
        print(f"KV timing: prefill {prefill:.3f}s / 1 group(s) ({prefill:.3f}s each); ", end="")
        print(f"decode {decode:.3f}s / {args.steps} step(s) ({speed})", flush=True)
    if args.json:
        memory = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        timing.update(warmup_stats=runs[0], rep_stats=runs[1:], peak_vram_gb=memory)
        generator = {} if args.mode == "plaintext" else {"mask_rng": GENERATORS[args.mode]}
        result = {"mode": "masked" if generator else "plaintext", **generator}
        result.update(model=args.model, seq_len=args.seq_len, new_tokens=args.steps + 1)
        result.update(
            timing=timing, gen_ids=tokens.tolist(), timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        )
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
