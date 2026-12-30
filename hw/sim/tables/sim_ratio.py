#!/usr/bin/env python3
"""Simulated ratio of a kernel: cycles with the extension / cycles without it, from data/sim_cycles.csv.

A row is one launch size and one stage: prng = with the CSPRNG Cores, full = also with the PINI Cores.
The cycles of all launch sizes are added.
base_factor, hw_factor: 1, or thread blocks of the launch / simulated thread blocks where the hardware kernel is
launched differently.
scale: for the softmax maximum at S = 4096, time of the software kernel with the 32 KB tile of the hardware kernel /
with its own tile, at least 1 (tensor_core.py); 1 for the other kernels.
usage: python3 sim_ratio.py      prints the ratios of all kernels
"""

import csv
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
EPILOGUE = "k_fin_ts|epilogue|k_fin_ts"  # mask generation and truncation after a GEMM, simulated as a kernel of its own


def read(name):
    return list(csv.DictReader(open(DATA / name)))


CYCLES = defaultdict(lambda: [0.0, 0.0])
for r in read("sim_cycles.csv"):
    x = CYCLES[r["sim_key"], r["stage"]]
    x[0] += int(r["base_cycles"]) * float(r["base_factor"])
    x[1] += int(r["hw_cycles"]) * float(r["hw_factor"]) * float(r["scale"])


def raw(key, stage):
    """ratio as simulated, or None"""
    base, hw = CYCLES.get((key, stage), (0, 0))
    return hw / base if base else None


def one(key):
    """with the CSPRNG Cores, with all extensions; at most 1"""
    if (key, "prng") not in CYCLES and (key, "full") not in CYCLES:
        raise KeyError(f"no simulation of {key}")
    p, f = raw(key, "prng"), raw(key, "full")
    p1 = 1.0 if p is None else min(1.0, p)
    return p1, min(p1, f if f is not None else p1)


def ratio(sim_key, alt_sim_key=""):
    """several keys, separated by ";": their mean; alt_sim_key: another tile size, the faster one counts"""
    q = [one(k) for k in sim_key.split(";")]
    p = min(1.0, sum(x[0] for x in q) / len(q))
    f = min(p, sum(x[1] for x in q) / len(q))
    if alt_sim_key:
        a = one(alt_sim_key)
        p = min(p, a[0])
        f = min(p, f, a[1])
    return p, f


if __name__ == "__main__":
    for k in dict.fromkeys(k for k, _ in CYCLES):
        print(f"{one(k)[0]:.6f} {one(k)[1]:.6f}  {k}")
