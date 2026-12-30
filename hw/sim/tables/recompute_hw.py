#!/usr/bin/env python3
"""Performance of Carnevale-HW (Figures 2 and 8, Section 7.4.2).

usage: python3 recompute_hw.py

For each phase:  HW ms = SW (Philox) ms x (1 - saved / wall)
                 saved = sum over the kernels of h100_ms x (1 - ratio) - extra_ms
ratio_from in data/h100_kernels.csv:
    sim        cycles with the extension / cycles without it (sim_ratio.py)
    timing     Tensor Core kernels: H100 timings with and without limb accumulation (tensor_core.py)
    unchanged  1
"""

import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True
from sim_ratio import ratio, read

STAGES = ("latc", "latc_prng", "latc_prng_pini")
MODELS = ("Llama-3-8B", "Qwen3-14B")
SEQ_LENS = (128, 256, 512, 1024, 2048, 4096)
LLMS = tuple(f"{m}_S{s}_b1" for m in MODELS for s in SEQ_LENS)
OTHERS = ("ResNet-20_b1", "BERT_b1", "train:resnet20_b128")
FHE_MS = {"llama": 370000, "resnet": 620, "bert": 36100}  # Cerium

saved, class_ms, class_rows, no_gain = defaultdict(float), Counter(), Counter(), Counter()
wrong = 0
for r in read("h100_kernels.csv"):
    ms, workload, phase, source = float(r["h100_ms"]), r["workload"], r["phase"], r["ratio_from"]
    listed = tuple(float(r[f"r_{s}"]) for s in STAGES)
    derived = {
        "sim": lambda: (1.0, *ratio(r["sim_key"], r["alt_sim_key"])),
        "unchanged": lambda: (1.0,) * 3,
        "timing": lambda: listed,
    }[source]()
    if max(abs(a - b) for a, b in zip(derived, listed)) > 2e-6:
        wrong += 1
        print(f"DIFF ratio of {workload} {phase} {r['kernel']}: table {listed}, {source} {derived}")
    for stage, x in zip(STAGES, derived):
        saved[workload, phase, stage] += ms * (1 - x) - float(r["extra_ms"] or 0)
    class_ms[source] += ms
    class_rows[source] += 1
    if source == "unchanged" and not r["note"].startswith("not a Carnevale"):
        no_gain[workload, phase] += ms

kernel_ms = {(r["workload"], r["phase"]): float(r["kernel_sum_ms"]) for r in read("phase_wall.csv")}
wall_ms = {
    (r["workload"], r["phase"]): max(float(r["wall_ms"]), float(r["kernel_sum_ms"])) for r in read("phase_wall.csv")
}
latency = defaultdict(dict)  # workload -> mode -> (prefill or step, decode, end-to-end) in ms
for r in read("h100_latency.csv"):
    latency[r["workload"]][r["mode"]] = tuple(float(r[k] or 0) for k in ("prefill_or_step_ms", "decode_ms", "e2e_ms"))


def factor(workload, phase, stage):
    """hardware time / software time; stage csprng = the CSPRNG Cores alone"""
    if stage == "csprng":
        gain = saved[workload, phase, "latc_prng"] - saved[workload, phase, "latc"]
    else:
        gain = saved[workload, phase, stage]
    return 1 - gain / wall_ms[workload, phase]


def hardware(workload, stage="latc_prng_pini"):
    """ms with the extension: (prefill, decode, end-to-end) or (step,)"""
    sw = latency[workload]["philox"]
    if workload in LLMS:
        prefill, decode = (sw[i] * factor(workload, phase, stage) for i, phase in enumerate(("prefill", "decode")))
        return prefill, decode, prefill + decode
    return (sw[0] * factor(workload, "step", stage),)


HW = {w: hardware(w) for w in LLMS + OTHERS}


def slowdown(workload):
    return [a / b for a, b in zip(HW[workload], latency[workload]["plain"])]


def span(values, digits, unit="x"):
    values = [f"{v:,.{digits}f}" for v in (min(values), max(values))]
    return (values[0] if values[0] == values[1] else "--".join(values)) + unit


def printed_values():
    first = [f"{m}_S128_b1" for m in MODELS]
    out = {}
    for i, phase in enumerate(("prefill", "decode", "e2e")):
        out[f"h100-llm-{phase}-hw-range"] = span([slowdown(w)[i] for w in first], 2)
        for w, name in zip(first, ("llama", "qwen")):
            out[f"h100-{name}-{phase}-hw"] = span([slowdown(w)[i]], 2)
        out[f"seq-{phase}-hw-baseline"] = span([slowdown(first[0])[i]], 1)
        out[f"seq-{phase}-hw-range"] = span([slowdown(f"{MODELS[0]}_S{s}_b1")[i] for s in (1024, 2048, 4096)], 1)
    out["h100-nonllm-inference-hw-range"] = span([slowdown(w)[0] for w in OTHERS[:2]], 2)
    for w, name in zip(OTHERS, ("resnet-inference", "bert-inference", "resnet-training")):
        out[f"h100-{name}-hw"] = span([slowdown(w)[0]], 2)
    for mode in ("aes", "chacha20", "philox"):
        out[f"h100-hw-vs-{mode}-range"] = span(
            [latency[w][mode][i] / x for w in (*first, *OTHERS) for i, x in enumerate(HW[w])], 2
        )
    fhe = {k: ms / HW[w][0] for (k, ms), w in zip(FHE_MS.items(), (first[0], *OTHERS[:2]))}
    out["h100-fhe-vs-hw-range"] = span(fhe.values(), 0)
    out.update({f"h100-{k}-fhe-vs-hw": span([v], 0) for k, v in fhe.items()})
    for i, phase in enumerate(("Prefill", "Decode")):  # Section 7.4.2: S = 4096, each step relative to the one before
        steps = []
        for m in MODELS:
            w = f"{m}_S4096_b1"
            ms = [latency[w]["chacha20"][i], *(hardware(w, s)[i] for s in ("csprng", "latc_prng", "latc_prng_pini"))]
            steps.append([100 * (1 - b / a) for a, b in zip(ms, ms[1:])])
        for name, values in zip(("Csprng", "Latc", "Pini"), zip(*steps)):
            out[f"hwAblation{name}{phase}Reduction"] = span(values, 2, "%")
    return out


def main():
    join = lambda values, form: " / ".join(form.format(v) for v in values)
    head = "workload", "plain ms", "Carnevale-HW ms", "slowdown", "SW Philox / HW", "no gain, % of kernel time"
    line = "{:22s}{:>30s}{:>32s}{:>24s}{:>24s}{:>28s}"
    print(line.format(*head))
    for w, hw in HW.items():
        plain, philox = latency[w]["plain"][: len(hw)], latency[w]["philox"]
        same = [100 * no_gain[w, p] / kernel_ms[w, p] for p in (("prefill", "decode") if w in LLMS else ("step",))]
        gain = [a / b for a, b in zip(philox, hw)]
        times = join(plain, "{:.3f}"), join(hw, "{:.3f}")
        print(line.format(w, *times, join(slowdown(w), "{:.2f}x"), join(gain, "{:.2f}x"), join(same, "{:.1f}")))
    share = {k: 100 * class_ms[k] / sum(class_ms.values()) for k in ("sim", "timing", "unchanged")}
    rows = (f"{class_rows[k]} {k} ({share[k]:.1f} % of the kernel time)" for k in share)
    print(f"\nkernel rows: {', '.join(rows)}\n")
    values, bad = printed_values(), 0
    for r in read("expected_values.csv"):
        ok = values[r["name"]] == r["printed"]
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} {r['name']:34s} recomputed {values[r['name']]:18s} paper {r['printed']}")
    print(
        f"{len(values) - bad} of {len(values)} printed values equal"
        + (f"; {wrong} kernel rows have another ratio than the table" if wrong else "")
    )
    return bad + wrong > 0


if __name__ == "__main__":
    sys.exit(main())
