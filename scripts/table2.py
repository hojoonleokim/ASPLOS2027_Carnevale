#!/usr/bin/env python3
"""Table 2: our GEMM and truncation gadgets and prior gadgets on H100."""

import argparse
import json
from pathlib import Path
from statistics import median

DEFAULT_LOGS = Path(__file__).resolve().parents[1] / "sw/logs/gadgets"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--logs", type=Path, default=DEFAULT_LOGS, help="folder with gemm, truncation, next_token (.json)")
LOGS = parser.parse_args().logs


def load(name):  # sw/run_table2.py can also measure the parts one by one
    file = LOGS / f"{name}.json"
    return json.loads(file.read_text()) if file.is_file() else []


gemm, truncation, tokens = load("gemm"), load("truncation"), load("next_token")
if not (gemm or truncation or tokens):
    raise SystemExit(f"no records in {LOGS}")


def ms(v):
    return f"{v:.{0 if v >= 100 else 1 if v >= 10 else 2}f}"


def table(head, rows):
    widths = [max(len(r[i]) for r in (head, *rows)) for i in range(len(head))]
    for r in (head, *rows):
        print("  ".join(x.ljust(w) if i == 0 else x.rjust(w) for i, (x, w) in enumerate(zip(r, widths))))
    print()


columns = list(dict.fromkeys(f"{r['operation']} {'M' if 'M' in r else 'S'}={r.get('M') or r.get('S')}" for r in gemm))
rows = {}
for r in gemm:
    rows.setdefault(r["gadget"], []).append(ms(median(r["times_ms"])))
if gemm:
    table(["GEMM (ms)", *columns], [[name, *values] for name, values in rows.items()])

same = {t["truncation"]: t["same_token_as_plaintext"] / (t["prompts"] * t["tokens_per_prompt"]) for t in tokens}
rows = []
for name in dict.fromkeys([r["gadget"] for r in truncation] + list(same)):
    rounds = [median(r["times_ms"]) for r in truncation if r["gadget"] == name]
    rows.append([name, ms(median(rounds)) if rounds else "-", f"{100 * same[name]:.1f}%" if name in same else "-"])
size = truncation[0]["elements"].bit_length() - 1 if truncation else 26
if rows:
    table(["Truncation", f"2^{size} elem. (ms)", "Same token"], rows)
