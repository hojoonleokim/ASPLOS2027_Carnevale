#!/usr/bin/env python3
"""Hardware ratios of the Tensor Core kernels from the times in data/timings (us per call).

software   kernel of Carnevale-SW (Philox)
latc       kernel with 64-bit limb accumulation
masks      mask generation and truncation of the kernel; their ratio with CSPRNG and PINI Cores comes from the
           simulator (k_fin_ts)

Each ratio has three values: with the LATC, + CSPRNG Cores, + PINI Cores.
"""

import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True
from sim_ratio import EPILOGUE, one, ratio, read

LAYERS = {"Llama-3-8B": 32, "Qwen3-14B": 40}
KERNELS = read("h100_kernels.csv")
CSPRNG, PINI = one(EPILOGUE)


def times(name):
    number = lambda v: float(v) if re.fullmatch(r"[\d.]+", v) else v
    return [{k: number(v) for k, v in r.items()} for r in read(f"timings/{name}.csv")]


def total(rows, key):
    return sum(r.get("calls", 1) * r[key] for r in rows)


def linear():
    """LLM prefill: times of all projections / time of the class in the profile"""
    layer = defaultdict(dict)
    for r in times("linear"):
        latc = min(r["latc"], r["latc_gemm"] + CSPRNG * r["masks"])
        layer[r["model"], int(r["prompt"]), int(r["limb_levels"])][r["projection"]] = (
            r["latc"],
            latc,
            min(latc, r["latc_gemm"] + PINI * r["masks"]),
        )
    out = {}
    for (model, prompt, levels), projection in layer.items():
        workload, count, ms = f"{model}_S{prompt}_b1", {2: 0, 3: 0}, {2: 0.0, 3: 0.0}
        for r in KERNELS:
            if (
                r["workload"] == workload
                and r["phase"] == "prefill"
                and "gemm_s8limb_wgmma" in r["kernel"]
                and "sk_finalize" not in r["kernel"]
            ):
                k = int(re.search(r"<RNG, ?(\d)", r["kernel"])[1])
                count[k] += int(r["launches"])
                ms[k] += float(r["h100_ms"])
        n = LAYERS[model]
        gate_up = count[3] * (
            1.0 if count[2] + count[3] == 4 * n else 0.5
        )  # layers whose gate and up projections need three limb levels
        calls = {"gu": gate_up} if levels == 3 else {"qkv": n, "o": n, "gu": n - gate_up, "dn": n}
        if ms[levels]:
            x = [min(1.0, sum(c * projection[p][i] for p, c in calls.items()) / 1000 / ms[levels]) for i in range(3)]
            out[workload, f"linear {levels}"] = x[0], min(x[:2]), min(x)
    return out


def attention_pv():
    """PV of the LLM prefill, with QK^T where the same kernel computes both"""
    t = {(r["product"], r["model"], int(r["prompt"])): r for r in times("attention_pv")}
    out = {}
    for _, model, prompt in t:
        workload = f"{model}_S{prompt}_b1"
        names = {
            r["kernel"]: int(r["launches"]) for r in KERNELS if r["workload"] == workload and r["phase"] == "prefill"
        }
        both = sum(n for k, n in names.items() if "llmsw_pv_kouter_exact_kernel" in k) >= 8 * LAYERS[model] or any(
            "llmsw_qk_prep_k_kernel" in k for k in names
        )
        rows = [t[p, model, prompt] for p in (("PV", "QK") if both else ("PV",))]
        out[workload, "attention PV"] = (min(1.0, total(rows, "latc") / total(rows, "software")),) * 3
    return out


def attention_qk():
    """QK^T of the LLM prefill (lower triangle), with the preparation of K"""
    out = {}
    for r in times("attention_qk"):
        software, gemm = r["software"] + r["software_prepare_k"], r["latc_prepare_k"] + r["latc_gemm"]
        a = min(1.0, max(r["latc_prepare_k"] + r["latc"], gemm + r["masks"]) / software)
        p = min(a, (gemm + CSPRNG * r["masks"]) / software)
        out[f"{r['model']}_S{int(r['prompt'])}_b1", "attention QK"] = a, p, p
    return out


def attention_decode(r, simulated):
    """one decode step: the faster of the timed kernel and the simulated software kernel"""
    software = r["software"]
    a = min(1.0, max(r["latc"], r["latc_no_truncation"] + r["truncation"]) / software)
    p, f = (min(a, (r["latc_no_masks"] + x * r["masks"]) / software) for x in (CSPRNG, PINI))
    f = min(p, f)
    return None if f >= simulated[1] - 1e-9 else (a, min(p, simulated[0]), min(p, f, *simulated))


def embedding(workload, kernel, ms):
    """product with the embedding table: ratio of the shapes that fit the kernel"""
    model = workload.split("_")[0]
    if model == "BERT":
        fits = [
            r for r in times("embedding") if r["model"] == "BERT-Base" and r["columns"] == (768 if ms > 0.05 else 64)
        ]
    else:
        tile = "x".join(re.search(r"GemmS8LimbCfgT<(\d+), ?(\d+), ?(\d+)", kernel).groups())
        full = tile in ("64x128x64", "128x192x128")
        fits = [
            r
            for r in times("embedding")
            if r["model"] == model and r["software_tile"] == tile and (r["columns"] > 64) == full
        ]
    return [r["latc"] / r["software"] for r in fits]


def convolution():
    """ResNet-20 inference (secret x public) and training (secret x secret)"""
    rows = {p: [r for r in times("convolution") if r["phase"] == p] for p in ("inference", "training")}
    for r in rows["inference"] + rows["training"]:
        r["latc"] = min(r["software"], r["latc"])
        r["best"] = min(r["latc"], r["latc_parts"]) if r["latc_parts"] else r["latc"]
    a, p = (total(rows["training"], k) / total(rows["training"], "software") for k in ("latc", "best"))
    return (total(rows["inference"], "latc") / total(rows["inference"], "software"),) * 3, (a, p, p)


def weight_gradient():
    rows = times("weight_gradient")
    return (total(rows, "latc") / total(rows, "software"),) * 3


def weight_gradient_sum_ms():
    """The kernels with limb accumulation split K into more parts, and more parts are added at the end."""
    first, *_, last = times("weight_gradient_sum")
    per_part = (last["time"] - first["time"]) / (last["parts"] - first["parts"]) / (first["rows"] * first["columns"])
    return (
        sum(
            r["calls"] * r["rows"] * r["columns"] * per_part * max(0, r["parts_latc"] - r["parts_software"])
            for r in times("weight_gradient")
        )
        / 1000
    )


def bert(products):
    rows = times(products)
    return (sum(min(r["software"], r["latc"]) for r in rows) / total(rows, "software"),) * 3


def softmax_scale():
    """softmax maximum at S = 4096: time of the 32 KB tile of the hardware kernel / software kernel, at least 1"""
    return {
        f"{r['model']}_S{int(r['prompt'])}_b1": max(1.0, r["software_32k_ms"] / r["software_ms"])
        for r in times("softmax_max")
    }


def ratios():
    """row of data/h100_kernels.csv: ratios"""
    llm = {**linear(), **attention_pv(), **attention_qk()}
    decode = {(f"{r['model']}_S{int(r['prompt'])}_b1", f"decode {r['product']}"): r for r in times("attention_decode")}
    inference, training = convolution()
    other = {
        "included": (0.0, 0.0, 0.0),
        "convolution": inference,
        "training convolution": training,
        "weight gradient": weight_gradient(),
        "BERT linear": bert("bert_linear"),
        "BERT attention": bert("bert_attention"),
    }
    out = {}
    for i, r in enumerate(KERNELS):
        if r["ratio_from"] != "timing":
            continue
        key = r["workload"], r["timing"]
        if r["timing"] == "embedding":
            out[i] = (next(x for x in embedding(r["workload"], r["kernel"], float(r["h100_ms"])) if x < 1),) * 3
        elif key in decode:
            out[i] = attention_decode(decode[key], ratio(r["sim_key"]) if r["sim_key"] else (1.0, 1.0))
        else:
            out[i] = llm.get(key) or other[r["timing"]]
    return out


def main():
    derived, bad = ratios(), 0
    for i, q in derived.items():
        r = KERNELS[i]
        listed = [float(r[k]) for k in ("r_latc", "r_latc_prng", "r_latc_prng_pini")]
        if q is None or max(abs(x - y) for x, y in zip(q, listed)) > 2e-6:
            bad += 1
            print("DIFFERENT", r["workload"], r["phase"], r["kernel"], listed, q)
    other = 0
    for r in KERNELS:
        if float(r["extra_ms"] or 0) and abs(float(r["extra_ms"]) - weight_gradient_sum_ms()) > 2e-6:
            other += 1
            print("DIFFERENT extra_ms", r["workload"], r["kernel"], r["extra_ms"], weight_gradient_sum_ms())
        if r["note"] == "timed, not faster" and min(embedding(r["workload"], r["kernel"], float(r["h100_ms"]))) < 1:
            other += 1
            print("DIFFERENT note", r["workload"], r["kernel"])
    scale = softmax_scale()
    for r in read("sim_cycles.csv"):
        want = scale[r["sim_key"].split("|")[0]] if "amax_pairwise_32k_kernel" in r["sim_key"] else 1.0
        if abs(float(r["scale"]) - want) > 5.1e-5:
            other += 1
            print("DIFFERENT scale", r["sim_key"], r["scale"], want)
    print(f"{len(derived) - bad} of {len(derived)} kernel rows have the ratio derived from the timings")
    return bad + other > 0


if __name__ == "__main__":
    sys.exit(main())
