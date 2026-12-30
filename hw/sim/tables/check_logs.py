#!/usr/bin/env python3
"""Compare the logs with the tables that recompute_hw.py reads.
usage: python3 check_logs.py [logs folder]      (default: ../logs)

data/h100_kernels.csv: launches and time of each kernel = sum over logs/profiles (torch.profiler on the H100)
data/sim_cycles.csv: cycles without and with hardware = last gpu_tot_sim_cycle of the logs in logs/simulator
data/sim_logs.csv: the logs of each row of data/sim_cycles.csv
    base_log, hw_log: runs without and with hardware (an empty hw_log stands for the cycles of base_log)
    grid, block: size of the launch in thread blocks, and of a thread block in threads
    thread_blocks, simulated_blocks: number of thread blocks in the launch and in the simulation
    sample: the simulated thread blocks (all, the first N, or every n-th)
    hw_grid, hw_block, hw_thread_blocks, hw_simulated_blocks: the same for hw_log
    hw_kernel: name of the kernel in hw_log, if it is another kernel
"""

import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True
from sim_ratio import read


def profile(path):
    """[launches, ms] of all kernels and copies"""
    j = json.loads(path.read_text())
    if "rows" in j:
        return sorted([r["count"], r["self_ms"]] for r in j["rows"])
    kernels = defaultdict(lambda: [0, 0.0])
    for e in j["traceEvents"]:
        if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"):
            kernels[e["name"]][0] += 1
            kernels[e["name"]][1] += e["dur"] / 1000
    return sorted(kernels.values())


def cycles(path):
    found = re.findall(rb"gpu_tot_sim_cycle\s*=\s*(\d+)", path.read_bytes())
    return found[-1].decode() if found else None


def factors_ok(t, r):
    """thread blocks of the launch / simulated thread blocks, or 1 if both runs simulate the same thread blocks"""
    factors = [float(t["base_factor"]), float(t["hw_factor"])]
    want = [
        int(r["thread_blocks"]) / int(r["simulated_blocks"]),
        int(r["hw_thread_blocks"]) / int(r["hw_simulated_blocks"]),
    ]
    same = r["grid"] == r["hw_grid"] and r["simulated_blocks"] == r["hw_simulated_blocks"]
    return (factors == [1.0, 1.0] and same) or max(abs(a / b - 1) for a, b in zip(factors, want)) < 1e-9


def main():
    logs = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "logs"
    if not (logs / "simulator").is_dir():
        sys.exit(f"no logs in {logs}: unpack them with scripts/unpack_logs.py")
    tables = defaultdict(list)
    for r in read("h100_kernels.csv"):
        tables[f"{r['workload'].replace(':', '_')}_{r['phase']}"].append([int(r["launches"]), float(r["h100_ms"])])
    files = sorted((logs / "simulator").rglob("*.log"))
    with ProcessPoolExecutor(8) as ex:
        measured = dict(zip(tables, ex.map(profile, [logs / "profiles" / f"{name}.json" for name in tables])))
        simulated = dict(
            zip((str(f.relative_to(logs / "simulator")) for f in files), ex.map(cycles, files, chunksize=32))
        )

    good = 0
    for name, rows in tables.items():
        same = [a[0] == b[0] and abs(a[1] - b[1]) < 6e-5 for a, b in zip(sorted(rows), measured[name])]
        good += sum(same)
        if len(rows) != len(measured[name]) or not all(same):
            print("differs:", name)
    count = sum(map(len, tables.values()))
    print(f"{good} of {count} rows of h100_kernels.csv have the launches and times of the profiles")

    bad = good != count
    good, table = 0, read("sim_cycles.csv")
    for t, r in zip(table, read("sim_logs.csv")):
        base = simulated.get(r["base_log"])
        hw = simulated.get(r["hw_log"]) if r["hw_log"] else base
        if (
            all(t[k] == r[k] for k in ("sim_key", "stage", "kernel_id"))
            and (base, hw) == (t["base_cycles"], t["hw_cycles"])
            and factors_ok(t, r)
        ):
            good += 1
        else:
            print("differs:", r["sim_key"], r["stage"], "logs:", base, hw, "table:", t["base_cycles"], t["hw_cycles"])
    print(f"{good} of {len(table)} rows of sim_cycles.csv have the cycles of the {len(files):,} simulator logs")
    return bad or good != len(table)


if __name__ == "__main__":
    sys.exit(main())
