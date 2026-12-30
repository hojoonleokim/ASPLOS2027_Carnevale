#!/usr/bin/env python3
"""Check a run of `run_ae.py --suite smoke`: accuracies, order of the modes, and slowdowns.

usage: check_smoke.py <results folder> [tolerance in percent]

The slowdowns must be within 25% of the paper on an H100 SXM or an RTX 5090, and within 40% on another H100.
The order must be plaintext, Philox, ChaCha20, AES, where times within 10% count as equal.
"""

import csv
import json
import sys
from pathlib import Path

MODES = ("plaintext", "philox", "chacha", "aes")
PAPER_GPUS = ("NVIDIA H100 80GB HBM3", "NVIDIA GeForce RTX 5090")

if len(sys.argv) < 2:
    sys.exit(__doc__)
run = json.loads((Path(sys.argv[1]) / "summary.json").read_text())
tolerance = float(sys.argv[2]) if len(sys.argv) > 2 else 25 if run["gpu"]["name"] in PAPER_GPUS else 40
expected = "expected_h100.csv" if run["gpu"]["arch"] == "sm_90" else "expected_rtx5090.csv"
with open(Path(__file__).with_name(expected)) as f:
    paper = {(r["cell"], r["mode"], r["phase"]): float(r["slowdown"]) for r in csv.DictReader(f)}
failed = 0


def check(ok, text):
    global failed
    failed += not ok
    print(f"[{'ok' if ok else 'FAIL'}] {text}")


print(f"{run['gpu']['name']}, tolerance {tolerance:g}%")
for key, cell in run["cells"].items():
    modes = {m: cell["modes"][m] for m in MODES if m in cell["modes"]}
    if cell["model"] in ("resnet20", "bert-base"):
        acc = {m: r["accuracy"] for m, r in modes.items()}
        good = all(a >= 0.8 and abs(a - acc.get("plaintext", a)) <= 0.07 for a in acc.values())
        check(good, f"{key}: accuracy " + ", ".join(f"{m} {a:.3f}" for m, a in acc.items()))
    for phase in ("prefill_ms", "decode_total_ms") if cell["seq_len"] else ("latency_ms",):
        times = [r[phase] for r in modes.values()]
        ordered = all(b > 0.9 * a for a, b in zip(times, times[1:]))
        check(ordered, f"{key}: {phase} " + ", ".join(f"{m} {t:.2f}" for m, t in zip(modes, times)))
        for m, r in modes.items():
            s, p = r.get("slowdown"), paper.get((key, m, phase))
            s = s[phase] if isinstance(s, dict) else s
            if m != "plaintext" and s and p:
                diff = 100 * (s / p - 1)
                check(abs(diff) <= tolerance, f"{key}: {phase} {m} slowdown {s:.2f}, paper {p:.2f} ({diff:+.0f}%)")
print("smoke run agrees with the paper" if run["cells"] and not failed else f"{failed} checks failed")
sys.exit(1 if failed or not run["cells"] else 0)
