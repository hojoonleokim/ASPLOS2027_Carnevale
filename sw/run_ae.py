#!/usr/bin/env python3
"""Run the workloads of Carnevale-SW on the local GPU and print latencies and slowdowns.

python sw/run_ae.py --suite smoke
python sw/run_ae.py --suite all --out-dir results
python sw/run_ae.py --model llama3-8b --seq-len 128,4096 --mode plaintext,aes
python sw/run_ae.py --model resnet20 --batch 1,64
python3 sw/run_ae.py --suite all --from-logs --arch sm_90 --out-dir sw/logs/h100
"""

import argparse
import csv
import json
import os
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import median

SW = Path(__file__).resolve().parent
CFG = json.loads((SW / "ae_config.json").read_text())
MODES = ("plaintext", "philox", "chacha", "aes")
SCRIPT = {"resnet20": "run_resnet20.py", "bert-base": "run_bert.py", "resnet20-train": "run_train.py"}
MODELS = (*CFG["models"], *SCRIPT)
SMOKE = (("resnet20", None, 1), ("bert-base", None, 1), ("resnet20-train", None, 128), ("llama3-8b", 128, 1))
SEED = 42
NUMBER = r"([0-9.]+)"
SMI = ["nvidia-smi", "-i", (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]]
if os.environ.get("CARNEVALE_UNGATED_LLAMA") == "1":
    CFG["models"]["llama3-8b"]["hf_id"] = CFG["models"]["llama3-8b"]["ungated"]


@dataclass
class Cell:
    model: str
    seq_len: "int | None"
    batch: int
    modes: list
    smoke: bool = False

    @property
    def llm(self):
        return self.model in CFG["models"]

    @property
    def key(self):
        return f"{self.model}_S{self.seq_len}_b{self.batch}" if self.llm else f"{self.model}_b{self.batch}"


def nvidia_smi(fields):
    query = [*SMI, f"--query-gpu={fields}", "--format=csv,noheader,nounits"]
    q = subprocess.run(query, capture_output=True, text=True)
    if q.returncode:
        sys.exit("nvidia-smi: " + (q.stdout + q.stderr).strip())
    return q.stdout.splitlines()[0].split(", ")


def gpu_state():
    name, mhz, watt, celsius = nvidia_smi("name,clocks.sm,power.draw,temperature.gpu")
    return f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {name}, {mhz} MHz, {watt} W, {celsius} C"


def plan(args, arch, memory):
    numbers = lambda text: [int(x) for x in text.split(",")] if text else None
    modes = list(MODES) if args.mode == "all" else args.mode.split(",")
    seq_lens, batches = numbers(args.seq_len), numbers(args.batch)
    if args.suite == "smoke":
        return [Cell(m, s, b, modes, True) for m, s, b in SMOKE if m not in CFG["models"] or memory >= 20]
    if args.model:
        models = args.model.split(",")
    else:
        llms = [m for m in CFG["models"] if m == "llama3-8b" or arch == "sm_90"]
        models = {"llm": llms, "nonllm": list(SCRIPT), "all": llms + list(SCRIPT)}[args.suite]
        seq_lens = seq_lens or (CFG["seq_lens"] if arch == "sm_90" else None)
        batches = batches or CFG["batches"][arch]
    if set(models) - set(MODELS) or set(modes) - set(MODES):
        sys.exit(f"models: {', '.join(MODELS)}; modes: {', '.join(MODES)}, all")
    cells = []
    for m in models:
        if m in CFG["models"]:
            cells += [Cell(m, s, 1, modes) for s in seq_lens or [128]]
        else:
            of_model = batches[m] if isinstance(batches, dict) else batches or CFG["batches"]["sm_90"][m]
            cells += [Cell(m, None, b, modes) for b in of_model]
    return cells


def command(cell, mode, metrics, repeats):
    """the command of one process"""
    if cell.llm:
        cmd = ["run_llm.py", "--model", CFG["models"][cell.model]["hf_id"], "--mode", mode, "--seq-len", cell.seq_len]
        cmd += ["--repeats", 1 if cell.smoke else repeats, "--json", metrics]
    else:
        cmd = [SCRIPT[cell.model], "--mode", mode, "--batch", cell.batch]
        if cell.smoke and cell.model != "resnet20-train":
            cmd += ["--images", 256] if cell.model == "resnet20" else ["--sentences", 32]
    return [sys.executable, *map(str, cmd), "--seed", str(SEED)]


def parse_llm(text):
    """median over the timed repetitions of one process (ms)"""
    reps = [(1000 * r["pf_wall_s"], 1000 * r["dec_wall_s"]) for r in json.loads(text)["timing"]["rep_stats"]]
    prefill, decode = zip(*reps)
    return {"prefill_ms": median(prefill), "decode_total_ms": median(decode), "end_to_end_ms": median(map(sum, reps))}


def parse_other(model, mode, batch, text):
    """samples per second of one process, and the accuracy (None for training: 30 steps)"""
    last = lambda pattern: float(re.findall(pattern, text)[-1])
    if model == "resnet20":
        return last(rf"samples\s+\d+,\s*samples/s:\s*{NUMBER}"), last(rf"acc\s+{NUMBER}")
    if model == "bert-base":
        return batch / last(rf"\({NUMBER}s/iter"), last(rf"'accuracy':\s*{NUMBER}")
    if mode == "plaintext":
        return last(rf"per-step plaintext-bf16-compiled time:\s*median\s+[0-9.]+s\s*\({NUMBER}\s*samples/s"), None
    return last(rf"per-step masked time:\s*median\s+[0-9.]+s\s+over\s+\d+\s+steps\s*\({NUMBER}\s*samples/s"), None


def measure(cell, args, folder, record):
    """run what is not in the folder yet, then add the medians of each mode. --from-logs: of the logs that are there"""
    count = (1 if cell.smoke else args.procs) if cell.llm else 2 if cell.smoke else args.reps
    if args.from_logs:
        count = len(list(folder.glob("*.log")))
    results = {m: [] for m in cell.modes}
    for n in range(count):
        turn = n % len(cell.modes)
        for mode in cell.modes[turn:] + cell.modes[:turn]:
            log = folder / (f"{mode}_p{n}.log" if cell.llm else f"{mode}_r{n}.log")
            result = log.with_suffix(".json") if cell.llm else log
            if not result.is_file():
                if args.from_logs:
                    continue
                folder.mkdir(parents=True, exist_ok=True)
                cmd = command(cell, mode, result, args.repeats)
                print(f"{cell.key} {mode} {n + 1}/{count}", flush=True)
                before = gpu_state()
                pipes = dict(stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
                p = subprocess.run(cmd, cwd=SW, **pipes)
                log = log.with_suffix(".failed") if p.returncode else log
                log.write_text(f"{before}\n{p.stdout.rstrip()}\n{gpu_state()}\n")
                if p.returncode:
                    print(*p.stdout.splitlines()[-12:], sep="\n")
                    sys.exit(f"{cell.key} {mode} failed, see {log}; the same command continues after the finished runs")
            text = result.read_text(errors="replace")
            results[mode].append(parse_llm(text) if cell.llm else parse_other(cell.model, mode, cell.batch, text))
    for mode, runs in results.items():
        if len(runs) < (1 if cell.llm else 2):
            continue
        if cell.llm:
            r = {k: median(x[k] for x in runs) for k in runs[0]}
            r["decode_tokens_per_s"] = 64 * 1000 / r["decode_total_ms"]
        else:
            rate = median(x[0] for x in runs[1:])
            accuracy = None if runs[0][1] is None else median(x[1] for x in runs[1:])
            r = {"latency_ms": 1000 * cell.batch / rate, "samples_per_s": rate, "accuracy": accuracy}
        record[mode] = r
    base = record.get("plaintext")
    for r in record.values() if base else ():
        r["slowdown"] = {k: r[k] / base[k] for k in list(r)[:3]} if cell.llm else r["latency_ms"] / base["latency_ms"]
    return record


def missing(cells, arch):
    """what setup_env.sh, prepare_assets.py, and build_kernels.sh have not made yet"""
    sys.path.insert(0, str(SW / "cutlass"))
    from kernels import names

    built = [
        f.name.split(".")[0].removeprefix("lib")
        for d in ("", "tuned_sw/build")
        for f in (SW / "cutlass" / d).glob("*.so")
    ]
    lacking = [m for m in ("maskedml_knobs", *names(arch[3:])) if m not in built]
    if lacking:
        sys.exit(f"kernels are missing ({', '.join(lacking)}): run sw/scripts/build_kernels.sh")
    models = {c.model for c in cells}
    needed = {
        "data/CIFAR10": {"resnet20", "resnet20-train"},
        "models/resnet20_cifar10.pt": {"resnet20"},
        "models/bert_base_sst2/config.json": {"bert-base"},
        "prompts/long_en.txt": set(CFG["models"]),
    }
    lacking = [path for path, users in needed.items() if users & models and not (SW / path).exists()]
    if lacking:
        sys.exit(f"missing: {', '.join(lacking)}: run sw/scripts/prepare_assets.py --all --retrain")
    from huggingface_hub import try_to_load_from_cache

    cached = lambda m: isinstance(try_to_load_from_cache(CFG["models"][m]["hf_id"], "config.json"), str)
    return {m for m in models & set(CFG["models"]) if not cached(m)}


def table(cells):
    """the medians of all cells: first the LLMs, then the other models"""
    row = lambda widths, values: " ".join(f"{v:<{-w}}" if w < 0 else f"{v:>{w}}" for w, v in zip(widths, values))
    number = lambda v, digits=2: "-" if v is None else f"{v:.{digits}f}"
    llms, others, lines = {}, {}, []
    for key, c in cells.items():
        (llms if c["seq_len"] else others)[key] = c["modes"]
    if llms:
        widths = -24, -10, 12, 12, 11, 9, 18, 7, 7
        head = "LLM inference,mode,prefill ms,decode ms,total ms,tokens/s,slowdown: prefill,decode,total"
        lines += [row(widths, head.split(","))]
        for key, modes in llms.items():
            for mode, r in modes.items():
                slowdowns = r.get("slowdown", dict.fromkeys(list(r)[:3])).values()
                lines.append(row(widths, (key, mode, *map(number, list(r.values())[:4]), *map(number, slowdowns))))
    if others:
        widths = -24, -10, 12, 12, 10, 9
        lines += ["", row(widths, "other models,mode,latency ms,samples/s,accuracy,slowdown".split(","))]
        for key, modes in others.items():
            for mode, r in modes.items():
                values = number(r["latency_ms"], 3), number(r["samples_per_s"]), number(r["accuracy"], 4)
                lines.append(row(widths, (key, mode, *values, number(r.get("slowdown")))))
    return "\n".join(lines)


def save(gpu, arch, cells, out):
    (out / "summary.json").write_text(json.dumps({"gpu": {"name": gpu, "arch": arch}, "cells": cells}, indent=2) + "\n")
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["cell", "mode", "phase", "latency_ms", "slowdown"])
        for key, c in cells.items():
            for mode, r in c["modes"].items():
                s = r.get("slowdown", "")
                for phase in ("prefill_ms", "decode_total_ms", "end_to_end_ms") if c["seq_len"] else ("latency_ms",):
                    x = s[phase] if isinstance(s, dict) else s
                    w.writerow([key, mode, phase, f"{r[phase]:.4f}", x if x == "" else f"{x:.4f}"])


def main(argv=None, write=True):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = p.add_mutually_exclusive_group(required=True)
    suites = "smoke", "llm", "nonllm", "all"
    what.add_argument("--suite", choices=suites, help="smoke: short runs; all: everything in the paper for this GPU")
    what.add_argument("--model", help=", ".join(MODELS))
    p.add_argument("--seq-len", help="prompt lengths of the LLMs, for example 128,4096")
    p.add_argument("--batch", help="batch sizes, for example 1,64")
    p.add_argument("--mode", default="all", help="plaintext, philox, chacha, aes, or all")
    p.add_argument("--out-dir", type=Path, help="folder for logs and results (default: sw/results/<time>)")
    p.add_argument("--procs", type=int, default=3, help="processes per LLM result (default: 3)")
    p.add_argument("--repeats", type=int, default=3, help="timed generations in each LLM process (default: 3)")
    p.add_argument(
        "--reps", type=int, default=4, help="processes per result of the other models, without the first (default: 4)"
    )
    p.add_argument("--lock-clocks", action="store_true", help="H100: 1,830 MHz during the LLM runs (needs root)")
    p.add_argument("--from-logs", action="store_true", help="run nothing, use the logs in --out-dir")
    p.add_argument("--arch", choices=("sm_90", "sm_120"), help="H100 or RTX 5090 (default: the local GPU)")
    p.add_argument("--dry-run", action="store_true", help="only print the commands")
    args = p.parse_args(argv)
    if args.from_logs and not (args.out_dir and args.arch):
        p.error("--from-logs needs --out-dir and --arch")
    if args.reps < 2:
        p.error("--reps must be at least 2")
    gpu, memory, arch = "", 80, args.arch
    if not (args.from_logs or args.dry_run and arch):
        gpu, memory, cap = nvidia_smi("name,memory.total,compute_cap")
        memory, arch = float(memory) / 1024, arch or "sm_" + cap.replace(".", "")
        if arch not in CFG["batches"]:
            sys.exit(f"{gpu} ({arch}) is not supported: use an H100 or an RTX 5090")
    out = (args.out_dir or SW / "results" / time.strftime("%Y%m%d_%H%M%S")).resolve()
    cells = plan(args, arch, memory)
    if args.dry_run:
        for c in cells:
            for mode in c.modes:
                print(shlex.join(command(c, mode, out / "raw" / c.key / f"{mode}_p0.json", args.repeats)))
        return
    if not args.from_logs:
        absent = missing(cells, arch)
        if absent and args.suite != "smoke":
            sys.exit(f"missing: {', '.join(absent)}: run sw/scripts/prepare_assets.py --llm {','.join(absent)}")
        if absent:
            print(f"skipped, not downloaded: {', '.join(absent)}")
        cells = [c for c in cells if c.model not in absent]
        os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(out / "inductor_cache"))
    summary = out / "summary.json"
    prev = json.loads(summary.read_text()) if summary.is_file() else {}
    earlier = prev.get("cells", {}) if not args.from_logs else {}
    if not gpu:
        gpu = prev.get("gpu", {}).get("name", "")
    results, clock = {}, None
    lock = args.lock_clocks and arch == "sm_90" and not args.from_logs
    try:
        for c in cells:
            if lock and clock != c.llm:
                clock = c.llm
                subprocess.run([*SMI, "-lgc", "1830,1830"] if clock else [*SMI, "-rgc"], check=True)
            modes = measure(c, args, out / "raw" / c.key, earlier.get(c.key, {}).get("modes", {}))
            if modes:
                results[c.key] = {"model": c.model, "seq_len": c.seq_len, "batch": c.batch, "modes": modes}
                if write and not args.from_logs:
                    save(gpu, arch, earlier | results, out)
    finally:
        if lock:
            subprocess.run([*SMI, "-rgc"], check=False)
    if not results:
        sys.exit(f"no logs in {out}")
    if write:
        save(gpu, arch, earlier | results, out)
    print(table(results))
    if write:
        print(f"\n{out}/summary.json, summary.csv")
    return results


if __name__ == "__main__":
    main()
