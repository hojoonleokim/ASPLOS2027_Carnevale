#!/usr/bin/env python3
"""Compare the slowdowns of a run with the paper.

usage: compare_expected.py <results folder> <expected_h100.csv | expected_rtx5090.csv> [tolerance in percent, default 5]
"""

import csv
import json
import sys
from pathlib import Path

# latency in ms that Cerium (FHE) reports, and its ratio to plaintext, Philox, ChaCha20, and AES in the paper
FHE = {
    "llama3-8b_S128_b1": (370000, "prefill_ms", (52223, 4592, 4088, 2468)),
    "resnet20_b1": (620, "latency_ms", (5795, 2691, 2351, 1539)),
    "bert-base_b1": (36100, "latency_ms", (71697, 12616, 9401, 5726)),
}

if len(sys.argv) < 3:
    sys.exit(__doc__)
cells = json.loads((Path(sys.argv[1]) / "summary.json").read_text())["cells"]
tolerance = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
n = off = missing = 0
print("cell                      mode       phase                 time ms    paper ms  slowdown    paper    diff")
with open(sys.argv[2]) as f:
    for e in csv.DictReader(f):
        m = cells.get(e["cell"], {}).get("modes", {}).get(e["mode"], {})
        s = m.get("slowdown")
        s = s[e["phase"]] if isinstance(s, dict) else s
        if s is None:
            missing += 1
            continue
        diff = 100 * (s / float(e["slowdown"]) - 1)
        n += 1
        off += abs(diff) > tolerance
        name = f"{e['cell']:26s}{e['mode']:11s}{e['phase']:17s}"
        times = f"{m[e['phase']]:12.3f}{float(e['latency_ms']):12.3f}"
        mark = " *" if abs(diff) > tolerance else ""
        print(f"{name}{times}{s:10.3f}{float(e['slowdown']):9.3f}{diff:+7.1f}%{mark}")
print(f"{n} values compared, {off} differ by more than {tolerance:g} %, {missing} values of the paper not in this run")
if "h100" in Path(sys.argv[2]).name:
    for cell, (fhe, phase, paper) in FHE.items():
        modes, ratios = cells.get(cell, {}).get("modes", {}), []
        for m, p in zip(("plaintext", "philox", "chacha", "aes"), paper):
            if m in modes:
                ratios.append(f"{m} {fhe / modes[m][phase]:,.0f}x (paper {p:,}x)")
        if ratios:
            print(f"FHE / {cell}: {', '.join(ratios)}")
sys.exit(1 if off or not n else 0)
