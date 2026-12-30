#!/usr/bin/env python3
"""Table 2 on H100: our GEMM and truncation gadgets and prior gadgets (ChaCha20).

python sw/run_table2.py --all --out-dir results_table2
python sw/run_table2.py --gemm --out-dir results_table2
python sw/run_table2.py --truncation --out-dir results_table2
python sw/run_table2.py --next-token --out-dir results_table2
python sw/run_table2.py --all --smoke --out-dir smoke_table2
python scripts/table2.py --logs results_table2
"""

import argparse
import concurrent.futures
import importlib
import json
import os
import subprocess
import sys
import sysconfig
import time
from pathlib import Path
from statistics import median

from run_ae import SMI, nvidia_smi

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

SW = Path(__file__).resolve().parent
CUTLASS = SW / "cutlass"
CFG = json.loads((SW / "ae_config.json").read_text())
LLAMA_ID = (
    CFG["models"]["llama3-8b"]["ungated"]
    if os.environ.get("CARNEVALE_UNGATED_LLAMA") == "1"
    else CFG["models"]["llama3-8b"]["hf_id"]
)

# (operation, size_dict, G, Gk, M, K, N, causal)
GEMM_SHAPES = [
    ("linear", {"M": 512}, 1, 1, 512, 4096, 4096, 0),
    ("linear", {"M": 1024}, 1, 1, 1024, 4096, 4096, 0),
    ("linear", {"M": 2048}, 1, 1, 2048, 4096, 4096, 0),
    ("linear", {"M": 4096}, 1, 1, 4096, 4096, 4096, 0),
    ("QK^T", {"S": 1024}, 32, 8, 1024, 128, 1024, 3),
    ("QK^T", {"S": 4096}, 32, 8, 4096, 128, 4096, 3),
    ("PV", {"S": 1024}, 32, 8, 1024, 1024, 128, 2),
]

# (display name, internal id, compile-time MASKEDML_TRUNC_VARIANT)
TRUNC_GADGETS = [
    ("ours", "ours", 0),
    ("Brosch et al. + Goubin", "goubin", 1),
    ("Brosch et al. + Coron et al.", "coron", 2),
    ("Athanasiou et al.", "athanasiou", 3),
]

# Llama-3-8B modules that execute truncation (built again for each prior gadget, into sw/cutlass/variants/<id>).
TRUNC_MODULES = [
    "ts_cuda",
    "gemm_int",
    "softmax_cuda",
    "rmsnorm_nt_cuda",
    "invsqrt_chain_cuda",
    "silu_poly_cuda",
    "rope_cuda",
    "recip_np2_cuda",
    "pini_mul_cuda",
    "bmm_pini_cuda",
    "bmm_tc_cuda",
    "exp_cuda",
    "dlin_tc_cuda",
    "gemm_wgmma_cuda",
    "llm_sw_tc_cuda",
    "bmm_tc_dec_cuda",
    "tsw_sk_lv2_nt128_wgs2_chacha",
]


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def smi_sample():
    query = [*SMI, "--query-gpu=name,clocks.sm,temperature.gpu,power.draw", "--format=csv,noheader,nounits"]
    q = subprocess.run(query, capture_output=True, text=True)
    if q.returncode:
        return {"gpu": "", "clock_mhz": 0, "temperature_c": 0, "power_w": 0.0}
    name, mhz, temp, power = q.stdout.splitlines()[0].split(", ")
    return {
        "gpu": name.strip(),
        "clock_mhz": int(float(mhz)),
        "temperature_c": int(float(temp)),
        "power_w": float(power),
    }


def gpu_record(s0, s1):
    return {
        "gpu": s0["gpu"],
        "clock_mhz": [s0["clock_mhz"], s1["clock_mhz"]],
        "temperature_c": [s0["temperature_c"], s1["temperature_c"]],
        "power_w": [s0["power_w"], s1["power_w"]],
    }


def split_shares(plain, gen):
    import torch

    hi = torch.randint(0, 1 << 32, plain.shape, generator=gen, dtype=torch.int64)
    lo = torch.randint(0, 1 << 32, plain.shape, generator=gen, dtype=torch.int64)
    s1 = (hi << 32) | lo
    return torch.cat([plain - s1, s1], dim=0)


def check_built(modules):
    built = {
        f.name.split(".")[0].removeprefix("lib") for d in ("", "tuned_sw/build") for f in (CUTLASS / d).glob("*.so")
    }
    lacking = [m for m in ("maskedml_knobs", *modules) if m not in built]
    if lacking:
        sys.exit(f"kernels are missing ({', '.join(lacking)}): run bash sw/scripts/build_kernels.sh")


# ---------------------------------------------------------------------------
# 1. GEMM gadgets
# ---------------------------------------------------------------------------
def run_gemm(out_dir, args):
    check_built(["prior_gemm_cuda", "bmm_tc_wgmma_packed_cuda"])
    import torch
    from cryptorch.runtime import cuda, rng

    cuda.configure("chacha", llm=True)
    rng.start(args.seed)
    prior_gemm = rng.register(importlib.import_module("prior_gemm_cuda"))

    warmup = 2 if args.smoke else 6
    min_iters = 3 if args.smoke else 25
    min_secs = 0.05 if args.smoke else 0.45
    max_iters = 5 if args.smoke else 200

    sent = torch.tensor([-10000 << 16], device="cuda", dtype=torch.int64)
    per_gadget = {"ours": [], "Athanasiou et al.": [], "Algorithm 1 (Cassiers et al.)": []}

    for idx, (op, size, G, Gk, M, K, N, causal) in enumerate(GEMM_SHAPES):
        label = f"{op} " + "=".join(map(str, next(iter(size.items()))))
        gen = torch.Generator(device="cpu").manual_seed(61000 + idx)
        rep = G // Gk
        a_plain = torch.randint(-32, 32, (1, G, M, K), generator=gen, dtype=torch.int64)
        if op == "PV" and causal == 2:
            a_plain = a_plain * torch.tril(torch.ones((M, K), dtype=torch.int64)).view(1, 1, M, K)
        b_plain = torch.randint(-32, 32, (1, Gk, K, N), generator=gen, dtype=torch.int64)

        x4 = split_shares(a_plain, gen).cuda().contiguous()
        y4 = split_shares(b_plain, gen).cuda().contiguous()
        y_nm = y4.transpose(-1, -2).contiguous()
        y_t = y_nm.transpose(-1, -2)  # [2, Gk, K, N] with K-contiguous layout (for linear & QK^T)
        y_prior = y4 if op == "PV" else y_t

        b_exp = b_plain.repeat_interleave(rep, dim=1) if rep > 1 else b_plain
        ref = torch.matmul(a_plain[0].to("cuda", torch.float64), b_exp[0].to("cuda", torch.float64)).long()

        def call_ours():
            if op == "PV":
                return cuda.bmm_tc_wgmma_packed.bmm_tc_wgmma_pv_hpc_raw(x4, y4, 11, 22, causal=causal)
            return cuda.bmm_tc_wgmma_packed.bmm_tc_wgmma_qk_hpc_raw(
                x4, y_nm, 11, 22, causal=causal, sent=sent if causal == 3 else None
            )

        arms = [
            ("ours", call_ours),
            (
                "Athanasiou et al.",
                lambda: prior_gemm.prior_gemm(x4, y_prior, prior_gemm.MODE_ATHANASIOU, 11, 22, causal),
            ),
            (
                "Algorithm 1 (Cassiers et al.)",
                lambda: prior_gemm.prior_gemm(x4, y_prior, prior_gemm.MODE_CASSIERS, 11, 22, causal),
            ),
        ]

        # Exact int64 reveal check on every gadget before timing.
        mask = torch.tril(torch.ones((M, N), dtype=torch.bool, device="cuda")) if causal == 3 else None
        for name, fn in arms:
            z = fn().reshape(2, G, M, N)
            torch.cuda.synchronize()
            rev = z[0] + z[1]
            ok = bool(torch.equal(rev[:, mask], ref[:, mask]) if mask is not None else torch.equal(rev, ref))
            if not ok:
                sys.exit(f"[gemm] reveal check failed for {name} on {label}")

        summary = []
        for group in (arms[:2], arms[2:]):
            for _ in range(warmup):
                for _, fn in group:
                    fn()
            torch.cuda.synchronize()

            s0 = smi_sample()
            raw = {name: [] for name, _ in group}
            t0 = time.perf_counter()
            it = 0
            while it < min_iters or (time.perf_counter() - t0 < min_secs and it < max_iters):
                rot = it % len(group)
                for name, fn in group[rot:] + group[:rot]:
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record()
                    fn()
                    ev1.record()
                    torch.cuda.synchronize()
                    raw[name].append(float(ev0.elapsed_time(ev1)))
                it += 1
            s1 = smi_sample()

            for name, _ in group:
                med = median(raw[name])
                per_gadget[name].append(
                    {
                        "gadget": name,
                        "operation": op,
                        **size,
                        "utc": utc_now(),
                        **gpu_record(s0, s1),
                        "median_ms": med,
                        "times_ms": raw[name],
                    }
                )
                summary.append(f"{name}={med:.2f}ms")
        print(f"[gemm] {label:16s}: " + ", ".join(summary), flush=True)
        del x4, y4, y_nm, y_t, ref
        torch.cuda.empty_cache()

    records = [r for name in per_gadget for r in per_gadget[name]]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "gemm.json"
    path.write_text("[\n" + ",\n".join(json.dumps(r) for r in records) + "\n]\n")
    print(f"[gemm] wrote {path}", flush=True)


# ---------------------------------------------------------------------------
# 2. Truncation latency
# ---------------------------------------------------------------------------
def _trunc_verify():
    import torch
    from cryptorch.runtime import cuda, rng

    cuda.configure("chacha")
    rng.start(42)
    prior_trunc = rng.register(importlib.import_module("prior_trunc_cuda"))
    fns = {
        "ours": cuda.ts.ts_trunc,
        "goubin": prior_trunc.goubin_trunc,
        "coron": prior_trunc.coron_trunc,
        "athanasiou": prior_trunc.athanasiou_trunc,
    }
    gen = torch.Generator(device="cpu").manual_seed(5)
    for n in (1, 7, 127, 256, 257, 1025, 65537):
        for k in (1, 8, 16, 32, 48):
            for bits in (60, 40):
                v = torch.randint(-(1 << bits), 1 << bits, (n,), generator=gen, dtype=torch.int64)
                hi = torch.randint(0, 1 << 32, (n,), generator=gen, dtype=torch.int64)
                lo = torch.randint(0, 1 << 32, (n,), generator=gen, dtype=torch.int64)
                x1 = (hi << 32) | lo
                xs = torch.cat([v - x1, x1]).cuda().contiguous()
                for key in ("goubin", "coron", "ours") if bits == 60 else ("athanasiou",):
                    out = fns[key](xs, k, 2, 1234)
                    diff = (out[:n] + out[n:]).cpu() - (v >> k)
                    if key in ("goubin", "coron"):
                        assert not diff.any(), f"exact truncation failed: {key} n={n} k={k}"
                    elif key == "ours":
                        assert ((diff >= 0) & (diff <= 1)).all(), f"ours truncation out of [0,1]: n={n} k={k}"
                    else:
                        assert ((diff >= -1) & (diff <= 2)).all(), f"athanasiou truncation error: n={n} k={k}"
    # Freshness check: every element receives a fresh mask and outputs change with the seed.
    # (ours uses 1-word short truncation with k+1=17 mask bits at k=16; prior gadgets use 64-bit masks.)
    z = torch.zeros(2 * (1 << 16), dtype=torch.int64, device="cuda")
    for key, fn in fns.items():
        o1 = fn(z, 16, 2, 99)
        o2 = fn(z, 16, 2, 100)
        uniq = o1[1 << 16 :].unique().numel()
        if key == "ours":
            assert uniq > (1 << 14), f"low mask diversity in {key}: {uniq}"
        else:
            assert uniq == (1 << 16), f"duplicate masks in {key}: {uniq}"
        assert not torch.equal(o1, o2), f"seed did not change output in {key}"


def _trunc_worker(spec_json):
    import torch
    from cryptorch.runtime import cuda, rng

    spec = json.loads(spec_json)
    cuda.configure("chacha")
    rng.start(spec["seed"])
    prior_trunc = rng.register(importlib.import_module("prior_trunc_cuda"))
    fn = {
        "ours": cuda.ts.ts_trunc,
        "goubin": prior_trunc.goubin_trunc,
        "coron": prior_trunc.coron_trunc,
        "athanasiou": prior_trunc.athanasiou_trunc,
    }[spec["id"]]

    n = spec["elements"]
    gen = torch.Generator(device="cpu").manual_seed(2026 + spec["round"])
    v = torch.randint(-(1 << 40), 1 << 40, (n,), generator=gen, dtype=torch.int64)
    hi = torch.randint(0, 1 << 32, (n,), generator=gen, dtype=torch.int64)
    lo = torch.randint(0, 1 << 32, (n,), generator=gen, dtype=torch.int64)
    x1 = (hi << 32) | lo
    xs = torch.cat([v - x1, x1]).cuda().contiguous()

    for i in range(spec["warmup"]):
        fn(xs, 16, 2, 1000 + i)
    torch.cuda.synchronize()

    s0 = smi_sample()
    times = []
    t0 = time.perf_counter()
    it = 0
    while it < spec["min_iters"] or (time.perf_counter() - t0 < spec["min_secs"] and it < spec["max_iters"]):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn(xs, 16, 2, 10000 + it)
        ev1.record()
        torch.cuda.synchronize()
        times.append(float(ev0.elapsed_time(ev1)))
        it += 1
    s1 = smi_sample()

    rec = {
        "gadget": spec["gadget"],
        "elements": n,
        "round": spec["round"],
        "utc": utc_now(),
        **gpu_record(s0, s1),
        "median_ms": median(times),
        "times_ms": times,
    }
    Path(spec["out"]).write_text(json.dumps(rec))


def run_truncation(out_dir, args):
    check_built(["ts_cuda", "prior_trunc_cuda"])
    print("[truncation] verifying correctness and mask freshness...", flush=True)
    _trunc_verify()
    print("[truncation] verification passed.", flush=True)

    n = (1 << 20) if args.smoke else (1 << 26)
    rounds = args.rounds if args.rounds is not None else (1 if args.smoke else 3)
    warmup = 5 if args.smoke else 50
    min_iters = 10 if args.smoke else 200
    min_secs = 0.2 if args.smoke else 3.0
    max_iters = 30 if args.smoke else 600

    out_dir.mkdir(parents=True, exist_ok=True)
    per_gadget = {name: [] for name, _, _ in TRUNC_GADGETS}
    tmp = out_dir / ".trunc_tmp.json"

    for r in range(1, rounds + 1):
        rot = (r - 1) % len(TRUNC_GADGETS)
        order = TRUNC_GADGETS[rot:] + TRUNC_GADGETS[:rot]
        for name, gid, _ in order:
            spec = {
                "gadget": name,
                "id": gid,
                "elements": n,
                "round": r,
                "warmup": warmup,
                "min_iters": min_iters,
                "min_secs": min_secs,
                "max_iters": max_iters,
                "seed": args.seed,
                "out": str(tmp),
            }
            subprocess.run([sys.executable, __file__, "--_trunc-worker", json.dumps(spec)], check=True)
            rec = json.loads(tmp.read_text())
            per_gadget[name].append(rec)
            print(
                f"[truncation] round {r}/{rounds} {name:30s}: {rec['median_ms']:.2f} ms ({len(rec['times_ms'])} iters)",
                flush=True,
            )
    if tmp.exists():
        tmp.unlink()

    records = [r for name, _, _ in TRUNC_GADGETS for r in per_gadget[name]]
    path = out_dir / "truncation.json"
    path.write_text("[\n" + ",\n".join(json.dumps(r) for r in records) + "\n]\n")
    print(f"[truncation] wrote {path}", flush=True)


# ---------------------------------------------------------------------------
# 3. Truncation next-token accuracy on Llama-3-8B (WikiText-2, 512 prompts x 2)
# ---------------------------------------------------------------------------
PROMPT_TOKENS = 126  # with the two next tokens: 128 positions


def _wikitext_prompts(model_id, n_prompts):
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    lines = [r["text"].strip() for r in ds if r["text"].strip() and not r["text"].strip().startswith("=")]
    all_ids = tok(" ".join(lines), add_special_tokens=False)["input_ids"]
    prompts = []
    for i in range(n_prompts):
        chunk = tok.decode(all_ids[i * 160 : (i + 1) * 160], skip_special_tokens=True).strip()
        ids = tok(chunk)["input_ids"][:PROMPT_TOKENS]
        assert len(ids) == PROMPT_TOKENS, f"prompt {i} is shorter than {PROMPT_TOKENS} tokens"
        prompts.append(ids)
    return prompts


def _build_reference(model_id, n_prompts, ref_path):
    import torch
    from transformers import AutoModelForCausalLM

    if ref_path.is_file():
        data = torch.load(ref_path, map_location="cpu", weights_only=False)
        if data.get("model") == model_id and len(data.get("prompts", [])) >= n_prompts:
            return data

    print(f"[next-token] building bf16 plaintext reference ({n_prompts} prompts, {model_id})...", flush=True)
    prompts = _wikitext_prompts(model_id, n_prompts)
    model = (
        AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="sdpa").eval().cuda()
    )
    ref_tokens = []  # per prompt: [r0 (after prefill), r1 (step 1), r2 (step 2)]
    with torch.no_grad():
        for i, ids in enumerate(prompts):
            x = torch.tensor([ids], dtype=torch.long, device="cuda")
            out = model(input_ids=x, use_cache=True)
            r0 = int(out.logits[0, -1].argmax().item())
            kv = out.past_key_values
            out1 = model(
                input_ids=torch.tensor([[r0]], dtype=torch.long, device="cuda"), past_key_values=kv, use_cache=True
            )
            r1 = int(out1.logits[0, -1].argmax().item())
            out2 = model(
                input_ids=torch.tensor([[r1]], dtype=torch.long, device="cuda"),
                past_key_values=out1.past_key_values,
                use_cache=False,
            )
            r2 = int(out2.logits[0, -1].argmax().item())
            ref_tokens.append([r0, r1, r2])
            if (i + 1) % 128 == 0 or i + 1 == n_prompts:
                print(f"[next-token] plaintext bf16 reference: {i + 1}/{n_prompts}", flush=True)
    del model
    torch.cuda.empty_cache()
    data = {"model": model_id, "prompts": prompts, "ref_tokens": ref_tokens}
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, ref_path)
    return data


def _build_variant_kernels(variant_id, variant_code):
    out_dir = CUTLASS / "variants" / variant_id
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = sysconfig.get_config_var("EXT_SUFFIX")

    def target_file(m):
        if m.startswith("tsw_"):
            return out_dir / "tuned_sw/build" / f"lib{m}.so"
        return out_dir / f"{m}{ext}"

    todo = [m for m in TRUNC_MODULES if not target_file(m).is_file()]
    if not todo:
        return out_dir

    print(f"[next-token] building {len(todo)} modules for variant '{variant_id}'...", flush=True)
    env = os.environ.copy()
    env["MASKEDML_TRUNC_VARIANT"] = str(variant_code)
    env["MASKEDML_BUILD_OUT"] = str(out_dir)
    env.setdefault("CUTLASS_PATH", str(SW / "third_party/cutlass"))
    env.setdefault("MAX_JOBS", "2")
    log_dir = CUTLASS / "build/logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    def compile_one(m):
        log = log_dir / f"{variant_id}_{m}.log"
        with open(log, "w") as lf:
            p = subprocess.run(
                [sys.executable, "setup.py", m, "90"], cwd=CUTLASS, env=env, stdout=lf, stderr=subprocess.STDOUT
            )
        if p.returncode:
            tail = log.read_text(errors="replace").splitlines()[-15:]
            raise RuntimeError(f"failed to build {m} for {variant_id} (see {log}):\n" + "\n".join(tail))

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(todo))) as pool:
        futs = {pool.submit(compile_one, m): m for m in todo}
        for fut in concurrent.futures.as_completed(futs):
            fut.result()
    print(f"[next-token] built variant '{variant_id}' in {out_dir}", flush=True)
    return out_dir


def _next_token_worker(spec_json):
    import torch
    from cryptorch.runtime.protocol import index
    from cryptorch.runtime.protocol.share import reveal
    from networks.masked_llm import Generator

    spec = json.loads(spec_json)
    ref = torch.load(spec["ref_path"], map_location="cpu", weights_only=False)
    n_prompts = spec["n_prompts"]
    prompts = ref["prompts"][:n_prompts]
    ref_tokens = ref["ref_tokens"][:n_prompts]

    timing = {}
    gen = Generator(spec["model_id"], prompts[0], 128, 160, "chacha", spec["seed"], timing)
    vocab = gen.config.vocab_size

    same = 0
    prefill_same = 0
    for i, (ids, (r0, r1, r2)) in enumerate(zip(prompts, ref_tokens)):
        gen.ids = ids
        gen.prefill()
        pred0 = int(torch.remainder(reveal(gen.token), vocab).item())
        prefill_same += int(pred0 == r0)

        # Two teacher-forced decode steps: feed r0 -> compare against r1; feed r1 -> compare against r2.
        gen.position.fill_(len(ids))
        for forced, target in ((r0, r1), (r1, r2)):
            tok_sh = index.encrypt_index(torch.tensor([[forced]], dtype=torch.long, device="cuda"), vocab)
            gen.token.copy_(tok_sh)
            gen.decode_graph.replay()
            pred = int(torch.remainder(reveal(gen.token), vocab).item())
            same += int(pred == target)
        if (i + 1) % 64 == 0 or i + 1 == n_prompts:
            done = (i + 1) * 2
            print(
                f"  [{spec['truncation']}] {i + 1}/{n_prompts} prompts: "
                f"same={same}/{done} ({100.0 * same / done:.1f}%), prefill={prefill_same}/{i + 1}",
                flush=True,
            )

    rec = {
        "truncation": spec["truncation"],
        "model": "Llama-3-8B",
        "prompts": n_prompts,
        "tokens_per_prompt": 2,
        "utc": utc_now(),
        "same_token_as_plaintext": same,
    }
    Path(spec["out"]).write_text(json.dumps(rec))


def run_next_token(out_dir, args):
    check_built(TRUNC_MODULES + ["embed_cuda", "amax_cuda", "argmax_cuda", "aes_rng_cuda", "bmm_tc_wgmma_packed_cuda"])

    n_prompts = args.prompts if args.prompts is not None else (8 if args.smoke else 512)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_path = out_dir / "ref_tokens.pt"
    _build_reference(LLAMA_ID, n_prompts, ref_path)

    records = []
    path = out_dir / "next_token.json"
    tmp = out_dir / ".next_token_tmp.json"
    for name, vid, vcode in TRUNC_GADGETS:
        env = os.environ.copy()
        if vcode != 0:
            vdir = _build_variant_kernels(vid, vcode)
            env["CARNEVALE_KERNEL_DIR"] = str(vdir)
        else:
            env.pop("CARNEVALE_KERNEL_DIR", None)
        spec = {
            "truncation": name,
            "model_id": LLAMA_ID,
            "n_prompts": n_prompts,
            "ref_path": str(ref_path),
            "seed": args.seed,
            "out": str(tmp),
        }
        print(f"[next-token] running {name} ({n_prompts} prompts x 2 tokens)...", flush=True)
        subprocess.run([sys.executable, __file__, "--_next-token-worker", json.dumps(spec)], env=env, check=True)
        rec = json.loads(tmp.read_text())
        records.append(rec)
        path.write_text("[\n" + ",\n".join(json.dumps(r) for r in records) + "\n]\n")
        pct = 100.0 * rec["same_token_as_plaintext"] / (n_prompts * 2)
        print(f"[next-token] {name:30s}: {rec['same_token_as_plaintext']}/{n_prompts * 2} ({pct:.1f}%)", flush=True)
    if tmp.exists():
        tmp.unlink()
    print(f"[next-token] wrote {path}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--all", action="store_true", help="run GEMM, truncation latency, and next-token accuracy")
    p.add_argument("--gemm", action="store_true", help="run the Table 2 GEMM gadget benchmark")
    p.add_argument("--truncation", action="store_true", help="run the Table 2 truncation latency benchmark")
    p.add_argument("--next-token", action="store_true", help="run the Table 2 Llama-3-8B next-token accuracy benchmark")
    p.add_argument(
        "--smoke", action="store_true", help="short verification run (fewer iterations, smaller N, 8 prompts)"
    )
    p.add_argument(
        "--prompts", type=int, help="number of WikiText-2 prompts for --next-token (default: 512, or 8 with --smoke)"
    )
    p.add_argument("--rounds", type=int, help="interleaved rounds for --truncation (default: 3, or 1 with --smoke)")
    p.add_argument("--seed", type=int, default=42, help="fixed seed for the masks (default: 42)")
    p.add_argument(
        "--lock-clocks", action="store_true", help="H100: lock GPU clock to 1,830 MHz during timing (needs root)"
    )
    p.add_argument("--out-dir", type=Path, help="folder for gemm.json, truncation.json, next_token.json")
    p.add_argument("--_trunc-worker", help=argparse.SUPPRESS)
    p.add_argument("--_next-token-worker", help=argparse.SUPPRESS)
    args = p.parse_args()

    if args._trunc_worker:
        _trunc_worker(args._trunc_worker)
        return
    if args._next_token_worker:
        _next_token_worker(args._next_token_worker)
        return

    do_gemm = args.all or args.gemm
    do_trunc = args.all or args.truncation
    do_tok = args.all or args.next_token
    if not (do_gemm or do_trunc or do_tok):
        p.error("select at least one of --all, --gemm, --truncation, --next-token")

    out_dir = (args.out_dir or SW / "results" / time.strftime("table2_%Y%m%d_%H%M%S")).resolve()
    lock = args.lock_clocks and nvidia_smi("compute_cap") == ["9.0"]
    try:
        if lock:
            subprocess.run([*SMI, "-lgc", "1830,1830"], check=True)
        if do_gemm:
            run_gemm(out_dir, args)
        if do_trunc:
            run_truncation(out_dir, args)
        if do_tok:
            run_next_token(out_dir, args)
    finally:
        if lock:
            subprocess.run([*SMI, "-rgc"], check=False)

    print()
    subprocess.run([sys.executable, str(SW.parent / "scripts/table2.py"), "--logs", str(out_dir)], check=True)


if __name__ == "__main__":
    main()
