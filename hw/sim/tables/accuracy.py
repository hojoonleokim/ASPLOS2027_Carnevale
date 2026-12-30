#!/usr/bin/env python3
"""Simulator accuracy: simulated / measured H100 cycles per kernel, from data/sim_vs_hw_kernels.csv."""

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True
from sim_ratio import read

GROUPS = {
    "LLM, S = 1024": lambda r: r["workload"].endswith("_S1024"),
    "LLM, S = 2048/4096": lambda r: r["workload"].endswith(("_S2048", "_S4096")),
    "ResNet-20 / BERT-Base": lambda r: "_S" not in r["workload"],
    "Figure 7": lambda r: True,
}


def show(name, rows):
    error = [100 * abs(float(r["sim_cycles"]) / float(r["hw_cycles"]) - 1) for r in rows]
    near = "  ".join(f"within{x}={sum(e <= x for e in error) / len(error):6.1%}" for x in (10, 20))
    mean, median = statistics.mean(error), statistics.median(error)
    print(f"{name:32s} n={len(error):3d}  {near}  mean|e|={mean:5.2f}%  median|e|={median:5.2f}%")


def main():
    rows = read("sim_vs_hw_kernels.csv")
    figure = [r for r in rows if r["group"] == "figure 7"]
    for name, chosen in GROUPS.items():
        show(name, [r for r in figure if chosen(r)])
    show("GEMM and attention, LLM decode", [r for r in rows if r["group"] != "figure 7"])


if __name__ == "__main__":
    main()
