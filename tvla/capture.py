#!/usr/bin/env python3
"""Power traces of plaintext (bf16) and Carnevale-SW (AES) on Jetson Orin NX or Thor, for scripts/table3.py --traces.

A block measures both variants with one input of each class, in random order.
"""

import argparse
import copy
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
from power import PowerSampler

SW = Path(__file__).resolve().parents[1] / "sw"
LLMS = {"qwen3-0.6b": "Qwen/Qwen3-0.6B-Base", "qwen3-8b": "Qwen/Qwen3-8B-Base"}

# (model, inputs): traces of each variant, batch, tokens, ms of a trace, repetitions in a trace of plaintext and of
# Carnevale-SW (0: as many as fill the time), ms of idle time before a trace, blocks that do not count
RUNS = {
    ("cnn", "two_images"): (800, 64, 0, 250.0, 0, 0, 40.0, 25),
    ("cnn", "1_vs_other_digits"): (1000, 64, 0, 250.0, 0, 0, 40.0, 25),
    ("resnet20", "two_images"): (800, 64, 0, 250.0, 0, 0, 40.0, 25),
    ("resnet20", "airplane_vs_frog"): (1000, 64, 0, 250.0, 0, 0, 40.0, 25),
    ("bert-base", "two_reviews"): (800, 4, 64, 250.0, 0, 0, 40.0, 25),
    ("bert-base", "length_8_vs_28"): (800, 4, 64, 250.0, 0, 0, 40.0, 25),
    ("bert-base", "length_4_vs_45"): (800, 4, 64, 250.0, 0, 0, 40.0, 25),
    ("qwen3-0.6b", "two_prompts"): (800, 8, 128, 200.0, 10, 1, 2.0, 6),
    ("qwen3-8b", "two_prompts"): (800, 2, 128, 200.0, 3, 1, 2.0, 4),
    ("qwen3-8b", "review_vs_math"): (800, 2, 128, 200.0, 3, 1, 2.0, 4),
}


def _hw64(x):
    """Hamming weights of 64-bit integers"""
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    return lut[x.view(np.uint8).reshape(x.shape + (8,))].sum(axis=-1)


def _median_index(labels, scores, cls):
    """The input of a class with the median score"""
    idx = np.where(labels == cls)[0]
    med = np.median(scores[idx])
    return [int(idx[np.argmin(np.abs(scores[idx] - med))])]


def _make_prep(torch, items, bs, dev):
    """items: all inputs and the tensors that the graphs of Carnevale-SW and of plaintext read"""

    def prep(idx):
        for pool, dst, dst_p in items:
            row = pool[idx].unsqueeze(0).expand(bs, *((-1,) * (pool.ndim - 1)))
            dst.copy_(row)
            if dst_p is not None:
                dst_p.copy_(dst)
        torch.cuda.synchronize(dev)

    return prep


def _train_mnist_cnn(torch, nn, net, ckpt, dev):
    import torchvision.datasets as tvd

    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    ds = tvd.MNIST(str(SW / "data/MNIST"), train=True, download=True)
    tx = ds.data.float().unsqueeze(1).to(dev) / 255.0
    ty = ds.targets.to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    net.train()
    for _ in range(12):
        for idx in torch.randperm(len(tx), device=dev).split(128):
            opt.zero_grad(set_to_none=True)
            loss_fn(net(tx[idx]), ty[idx]).backward()
            opt.step()
    torch.save(net.state_dict(), ckpt)


def _build_vision(torch, args, bs, dev):
    """CNN on MNIST or ResNet-20 on CIFAR-10"""
    import torch.nn as nn
    import torchvision.datasets as tvd
    from cryptorch.compiler import compile
    from cryptorch.runtime.graph import Graph, MaskedGraph

    if args.model == "cnn":

        class _AvgPool2(nn.Module):
            def forward(self, x):
                b, c, h, w = x.shape
                return x.reshape(b, c, h // 2, 2, w // 2, 2).mean((3, 5))

        class _CNN(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Conv2d(1, 16, 5, padding=2),
                    nn.ReLU(),
                    _AvgPool2(),
                    nn.Conv2d(16, 32, 5, padding=2),
                    nn.ReLU(),
                    _AvgPool2(),
                    nn.Flatten(),
                    nn.Linear(32 * 7 * 7, 10),
                )

            def forward(self, x):
                return self.net(x)

        net = _CNN().to(dev)
        ckpt = SW / "models/mnist_cnn.pt"
        ds = tvd.MNIST(str(SW / "data/MNIST"), train=False, download=True)
        if ckpt.is_file():
            net.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True))
        else:
            _train_mnist_cnn(torch, nn, net, ckpt, dev)
        test_x = ds.data.float().unsqueeze(1) / 255.0
        labels = ds.targets.numpy()
        score = test_x.mean(dim=(1, 2, 3)).numpy()
        cls_a, cls_b = 1, 8
        shape = (bs, 1, 28, 28)
    else:
        from networks.cifar10 import CHECKPOINT
        from networks.resnet20 import ResNet20

        if not CHECKPOINT.is_file():
            sys.exit(f"missing {CHECKPOINT}; run: python sw/scripts/prepare_assets.py --retrain")
        net = ResNet20().to(dev)
        net.load_state_dict(torch.load(CHECKPOINT, map_location=dev, weights_only=True))
        ds = tvd.CIFAR10(str(SW / "data/CIFAR10"), train=False, download=True)
        mu = torch.tensor((0.4914, 0.4822, 0.4465)).view(1, 3, 1, 1)
        sd = torch.tensor((0.2471, 0.2435, 0.2616)).view(1, 3, 1, 1)
        test_x = (torch.from_numpy(ds.data).permute(0, 3, 1, 2).float() / 255.0 - mu) / sd
        labels = np.asarray(ds.targets, dtype=np.int64)
        score = _hw64(np.round(test_x.numpy() * 65536.0).astype(np.int64)).mean(axis=(1, 2, 3))
        cls_a, cls_b = 0, 6
        shape = (bs, 3, 32, 32)

    net.eval()
    if args.inputs == "two_images":
        pool0 = _median_index(labels, score, cls_a)
        pool1 = _median_index(labels, score, cls_b)
    else:
        pool0 = np.where(labels == cls_a)[0].tolist()
        mask1 = labels != cls_a if args.model == "cnn" else labels == cls_b
        pool1 = np.where(mask1)[0].tolist()

    pool_gpu = test_x.to(dev).to(torch.bfloat16).to(torch.float32).contiguous()
    plain = copy.deepcopy(net).to(torch.bfloat16).eval()
    xb = torch.zeros(shape, device=dev)
    xb_p = torch.zeros(shape, device=dev, dtype=torch.bfloat16)
    compiled = compile(net, (xb,), secrets=["x"])

    def plain_step():
        return plain(xb_p)

    def masked_step():
        return compiled.module(xb)

    with torch.no_grad():
        plain_graph = Graph(plain_step)
        masked_graph = MaskedGraph(masked_step)
    prep = _make_prep(torch, [(pool_gpu, xb, xb_p)], bs, dev)
    return prep, plain_graph.replay, masked_graph, pool0, pool1, float(compiled.output_scales[0]), {}


def _build_bert(torch, args, bs, seq_len, dev):
    """BERT-Base on short and long movie reviews (SST-2)"""
    from cryptorch.compiler import CompileConfig, compile
    from cryptorch.runtime.graph import Graph, MaskedGraph
    from datasets import load_dataset
    from networks import bert
    from transformers import AutoTokenizer

    ckpt = SW / "models/bert_base_sst2"
    if not (ckpt / "config.json").is_file():
        sys.exit(f"missing {ckpt}; run: python sw/scripts/prepare_assets.py --retrain")
    net, _ = bert.load(ckpt)
    tok = AutoTokenizer.from_pretrained(str(ckpt))
    seen = {}
    for split in ("validation", "train"):
        for row in load_dataset("nyu-mll/glue", "sst2", split=split):
            if len(seen) >= 20000:
                break
            sent = row["sentence"]
            if sent not in seen:
                ids = tok.encode(sent, add_special_tokens=False)
                if ids:
                    seen[sent] = (split, ids)

    pos_ids = torch.arange(seq_len, device=dev).unsqueeze(0)

    def encode(recs):
        id_rows = []
        mask_rows = []
        for _, raw in recs:
            body = raw[: seq_len - 2]
            pad_n = max(0, seq_len - len(body) - 2)
            id_rows.append([tok.cls_token_id] + body + [tok.sep_token_id] + [tok.pad_token_id] * pad_n)
            mask_rows.append([0.0] * (len(body) + 2) + [-48.0] * pad_n)
        chunks = []
        with torch.no_grad():
            for i in range(0, len(id_rows), 64):
                t = torch.tensor(id_rows[i : i + 64], dtype=torch.long, device=dev)
                words = net.bert.embeddings.word_embeddings(t)
                chunks.append(net.bert.embeddings(words, torch.zeros_like(t), pos_ids).float().cpu())
        emb = torch.cat(chunks, dim=0)
        mask = torch.tensor(mask_rows, dtype=torch.float32).view(-1, 1, 1, seq_len)
        return emb, mask

    smax, lmin = (4, 45) if args.inputs == "length_4_vs_45" else (8, 28)
    short = [r for r in seen.values() if 3 <= len(r[1]) + 2 <= smax][:240]
    long = [r for r in seen.values() if len(r[1]) + 2 >= lmin][:240]
    if args.inputs == "two_reviews":

        def pick_review(cands, target):
            val = [r for r in cands if r[0] == "validation"] or cands
            dists = [abs(min(len(r[1]) + 2, seq_len) - target) for r in val]
            best_d = min(dists)
            near = [r for r, d in zip(val, dists) if d == best_d]
            emb_near, _ = encode(near)
            hw = _hw64(np.round(emb_near.numpy() * 65536.0).astype(np.int64)).mean(axis=(1, 2))
            return near[int(np.argmin(np.abs(hw - np.median(hw))))]

        emb, mask = encode([pick_review(short, 6), pick_review(long, 36)])
        pool0, pool1 = [0], [1]
    else:
        emb, mask = encode(short + long)
        pool0 = list(range(len(short)))
        pool1 = list(range(len(short), len(short) + len(long)))

    pool_e = emb.to(torch.bfloat16).to(torch.float32).to(dev).contiguous()
    pool_m = mask.to(torch.bfloat16).to(torch.float32).to(dev).contiguous()
    plain = copy.deepcopy(net).to(torch.bfloat16).eval()
    hid = net.classifier.in_features
    xb = torch.zeros((bs, seq_len, hid), device=dev)
    xb_p = torch.zeros((bs, seq_len, hid), device=dev, dtype=torch.bfloat16)
    mb = torch.zeros((bs, 1, 1, seq_len), device=dev)
    mb_p = torch.zeros((bs, 1, 1, seq_len), device=dev, dtype=torch.bfloat16)
    cfg = CompileConfig(softmax_iters=3, qkv_concat=True)
    compiled = compile(net, (xb, mb), secrets=["x", "mask"], config=cfg)

    def plain_step():
        return plain(xb_p, mb_p)

    def masked_step():
        return compiled.module(xb, mb)

    with torch.no_grad():
        plain_graph = Graph(plain_step)
        masked_graph = MaskedGraph(masked_step)
    prep = _make_prep(torch, [(pool_e, xb, xb_p), (pool_m, mb, mb_p)], bs, dev)
    return prep, plain_graph.replay, masked_graph, pool0, pool1, float(compiled.output_scales[0]), {}


def _select_llm_prompts(torch, args, tok, plain, bs, seq_len, dev):
    """Tokens of the prompts, their numbers in each class, and the names of the classes"""
    from datasets import load_dataset

    def chunks(texts, limit):
        seen = {}
        for text in texts:
            if len(seen) >= limit:
                break
            ids = tok.encode(text.strip(), add_special_tokens=False)
            if len(ids) >= seq_len:
                seen.setdefault(tuple(ids[:seq_len]), list(ids[:seq_len]))
        return list(seen.values())

    if args.prompt_a is not None:
        seqs = []
        for text in (args.prompt_a, args.prompt_b):
            ids = tok.encode(text, add_special_tokens=False)
            if not ids:
                sys.exit("empty prompt")
            seqs.append((ids * (seq_len // len(ids) + 1))[:seq_len])
        return seqs, [0], [1], ["prompt A", "prompt B"]

    gsm_ds = load_dataset("openai/gsm8k", "main", split="train")
    gsm = [f"Question: {r['question']}\nSolution: {r['answer']}" for r in gsm_ds]
    if args.inputs == "two_prompts":
        mbpp = []
        for split in ("train", "test", "validation"):
            for r in load_dataset("google-research-datasets/mbpp", "full", split=split):
                if r.get("test_list"):
                    mbpp.append("\n".join(r["test_list"] * 6))
        ca = chunks(mbpp, 160)
        cb = chunks(gsm, 160)
        pop8 = torch.tensor([bin(i).count("1") for i in range(256)], dtype=torch.int32, device=dev)
        acc = [None]
        scores = []

        def hook(_mod, inp):
            b = inp[0].detach().to(torch.bfloat16).view(torch.uint16).to(torch.int32)
            diff = b[:, 1:] ^ b[:, :-1]
            val = (pop8[diff & 255] + pop8[(diff >> 8) & 255]).float().mean(dim=(1, 2)).cpu()
            acc[0] = val if acc[0] is None else acc[0] + val

        hooks = [ly.mlp.down_proj.register_forward_pre_hook(hook) for ly in plain.model.layers]
        cands = ca + cb
        with torch.no_grad():
            for i in range(0, len(cands), bs):
                acc[0] = None
                batch = torch.tensor(cands[i : i + bs], dtype=torch.long, device=dev)
                plain(input_ids=batch, use_cache=False, logits_to_keep=1)
                scores.append(acc[0])
        for h in hooks:
            h.remove()
        sc = torch.cat(scores).numpy()
        best_a = ca[int(np.argmin(sc[: len(ca)]))]
        best_b = cb[int(np.argmax(sc[len(ca) :]))]
        return [best_a, best_b], [0], [1], ["structured text", "math (GSM8K)"]

    imdb_texts = [r["text"] for r in load_dataset("stanfordnlp/imdb", split="test")]
    ca = chunks(imdb_texts, 200)
    cb = chunks(gsm, 200)
    pool0 = list(range(len(ca)))
    pool1 = list(range(len(ca), len(ca) + len(cb)))
    return ca + cb, pool0, pool1, ["movie review (IMDb)", "math (GSM8K)"]


def _build_llm(torch, args, bs, seq_len, dev):
    """Prefill of Qwen3"""
    from cryptorch.compiler import CompileConfig, compile
    from cryptorch.runtime.graph import MaskedGraph
    from cryptorch.runtime.protocol import index, limbs
    from networks import llm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_id = LLMS[args.model]
    tok = AutoTokenizer.from_pretrained(hf_id)
    plain = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.bfloat16, attn_implementation="sdpa")
    plain = plain.to(dev).eval()
    seqs, pool0, pool1, classes = _select_llm_prompts(torch, args, tok, plain, bs, seq_len, dev)
    all_ids = torch.tensor(seqs, dtype=torch.long, device=dev).contiguous()

    class PrefillLogits(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, input_ids, attn_mask, cos, sin):
            x = torch.ops.cryptorch.embed(input_ids, self.net.model["embed_tokens"].weight)
            return self.net(x, attn_mask, cos, sin)[0]

    net, cfg = llm.load(hf_id)
    slots = torch.arange(seq_len)
    visible = slots.view(1, seq_len) <= slots.view(seq_len, 1)
    attn_mask = torch.where(visible, 0.0, -10000.0).view(1, 1, seq_len, seq_len).expand(bs, 1, seq_len, seq_len)
    attn_mask = attn_mask.contiguous()
    cos, sin = llm.rotary(cfg, slots)
    cos = cos[None, None]
    sin = sin[None, None]
    ids_cpu = torch.zeros((bs, seq_len), dtype=torch.long)
    compile_cfg = CompileConfig(qkv_concat=2 * bs * seq_len <= 512, weight_pack=True)
    compiled = compile(
        PrefillLogits(net),
        (ids_cpu, attn_mask, cos, sin),
        secrets=["input_ids", "attn_mask"],
        config=compile_cfg,
    )
    del net
    gc.collect()
    for node in compiled.module.graph.nodes:
        if node.target is index.embed_masked:
            index.prepare_table(compiled.module.get_parameter(node.args[0].target))
        if node.target in (limbs.linear, limbs.linear_residual):
            limbs.prepare(compiled.module.get_parameter(node.args[1].target))
    for tensor in (*compiled.module.parameters(), *compiled.module.buffers()):
        if tensor.dim() < 2:
            tensor.data = tensor.data.to(dev)

    attn_mask = attn_mask.to(dev)
    cos = cos.to(dev)
    sin = sin.to(dev)
    ids_buf = torch.zeros((bs, seq_len), dtype=torch.long, device=dev)
    vocab = int(cfg.vocab_size)

    def plain_step():
        logits = plain(input_ids=ids_buf, use_cache=False, logits_to_keep=1).logits[:, -1, :]
        logits.argmax(dim=-1)
        return logits

    def masked_step():
        logits = compiled.module(ids_buf, attn_mask, cos, sin)[:, -1, :].contiguous()
        index.argmax(logits, vocab)
        return logits

    with torch.no_grad():
        masked_graph = MaskedGraph(masked_step)
    prep = _make_prep(torch, [(all_ids, ids_buf, None)], bs, dev)
    extra = {"model": hf_id, "prompt_tokens": seq_len, "classes": classes}
    return prep, plain_step, masked_graph, pool0, pool1, float(compiled.output_scales[0]), extra


def _col(rows, key, dtype):
    return np.array([row[key] for row in rows], dtype=dtype)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=sorted({m for m, _ in RUNS}))
    p.add_argument("--inputs", help="the two inputs or classes of inputs, see README.md")
    p.add_argument("--out", required=True, type=Path, help="NumPy file for scripts/table3.py --traces")
    p.add_argument("--traces", type=int, help="traces of each variant (default: as in the paper)")
    p.add_argument("--prompt-a", help="own prompts for the LLMs, repeated or cut to 128 tokens")
    p.add_argument("--prompt-b")
    args = p.parse_args()
    if (args.prompt_a is None) != (args.prompt_b is None):
        sys.exit("pass both --prompt-a and --prompt-b")
    if args.prompt_a is not None:
        if args.model not in LLMS:
            sys.exit("--prompt-a/--prompt-b apply to LLMs only")
        args.inputs = args.inputs or "two_prompts"
    if (args.model, args.inputs) not in RUNS:
        valid = ", ".join(inp for m, inp in RUNS if m == args.model)
        sys.exit(f"invalid --inputs {args.inputs!r} for {args.model}; choose from {valid}")

    def_traces, bs, seq_len, win_ms, plain_reps, masked_reps, settle_ms, cfg_warmup = RUNS[args.model, args.inputs]
    traces = def_traces if args.traces is None else args.traces
    if traces < 4:
        sys.exit("--traces must be at least 4")
    blocks = (traces + 1) // 2
    reps = [plain_reps, masked_reps]

    if str(SW) not in sys.path:
        sys.path.insert(0, str(SW))
    import torch
    from cryptorch.runtime import cuda
    from cryptorch.runtime import rng as srng
    from cryptorch.runtime.protocol.share import reveal

    dev = "cuda:0"
    torch.cuda.set_device(0)
    cuda.configure("aes", llm=args.model in LLMS)
    srng.start()

    if args.model in ("cnn", "resnet20"):
        prep, plain_run, masked_graph, pool0, pool1, scale, extra = _build_vision(torch, args, bs, dev)
    elif args.model == "bert-base":
        prep, plain_run, masked_graph, pool0, pool1, scale, extra = _build_bert(torch, args, bs, seq_len, dev)
    else:
        prep, plain_run, masked_graph, pool0, pool1, scale, extra = _build_llm(torch, args, bs, seq_len, dev)
    gc.collect()
    torch.cuda.empty_cache()

    with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
        prep(pool0[0])
        p_out = plain_run().float()
        m_out = masked_graph.replay()
        torch.cuda.synchronize(dev)
        dec = reveal(m_out).to(torch.float64) / scale
        cos = float(torch.nn.functional.cosine_similarity(dec.float().reshape(-1), p_out.reshape(-1), dim=0).item())
        if not torch.isfinite(dec).all() or not math.isfinite(cos) or cos < 0.95:
            sys.exit(f"output mismatch (cosine={cos:.6f})")
        print(f"check ok: cosine={cos:.6f}", flush=True)

        def run_trace(is_masked, n):
            if not is_masked:
                for _ in range(n):
                    plain_run()
            else:
                masked_graph.seeds.refill()
                for _ in range(n):
                    masked_graph.graph.replay()
            torch.cuda.synchronize(dev)

        for idx, n_cal in ((0, 10), (1, 4)):
            if reps[idx] == 0:
                run_trace(idx, 2)
                t0 = time.perf_counter()
                run_trace(idx, n_cal)
                per_call_ms = max((time.perf_counter() - t0) * 1e3 / n_cal, 1e-3)
                reps[idx] = max(1, math.ceil(win_ms / per_call_ms))
        print(f"capture: {args.model} {args.inputs} blocks={blocks} bs={bs} reps={tuple(reps)}", flush=True)

        order_rng = random.Random(2026)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        rows = []
        with PowerSampler() as poller:
            for _ in range(min(cfg_warmup, max(2, blocks // 2))):
                prep(pool0[0])
                run_trace(0, reps[0])
                run_trace(1, reps[1])
            for blk in range(blocks):
                ids_blk = (order_rng.choice(pool0), order_rng.choice(pool1))
                tasks = [(0, 0), (0, 1), (1, 0), (1, 1)]
                order_rng.shuffle(tasks)
                for is_masked, cls in tasks:
                    inp_id = ids_blk[cls]
                    prep(inp_id)
                    if settle_ms > 0:
                        time.sleep(settle_ms * 1e-3)
                    t0 = time.monotonic_ns()
                    ev0.record()
                    run_trace(is_masked, reps[is_masked])
                    ev1.record()
                    torch.cuda.synchronize(dev)
                    t1 = time.monotonic_ns()
                    sample = poller.window(t0, t1)
                    sample.update(
                        block=blk,
                        masked=is_masked,
                        cls=cls,
                        id=inp_id,
                        comp_ms=float(ev0.elapsed_time(ev1)),
                    )
                    rows.append(sample)

    info = {"rail": poller.hw["rail"], "csprng": "aes", "batch": bs, "window_ms": win_ms, "reps": reps, **extra}
    if poller.board == "thor":
        payload = {
            "block": _col(rows, "block", np.int32),
            "masked": _col(rows, "masked", np.int8),
            "cls": _col(rows, "cls", np.int8),
            "prompt_id": _col(rows, "id", np.int32),
            "gpu_w": np.stack([r["gpu_w"] for r in rows]),
            "vin_w": np.stack([r["vin_w"] for r in rows]),
            "gpu_energy_mj": _col(rows, "gpu_energy_mj", np.float64),
            "vin_energy_mj": _col(rows, "vin_energy_mj", np.float64),
            "dur_ms": _col(rows, "dur_ms", np.float64),
            "n_samples": _col(rows, "n_samples", np.int32),
            "info": np.array(json.dumps(info)),
        }
    else:
        payload = {"info": np.array(json.dumps(info))}
        for arm, flag in (("plain", 0), ("masked", 1)):
            sub = [r for r in rows if r["masked"] == flag]
            payload[f"{arm}_cls"] = _col(sub, "cls", np.int64)
            payload[f"{arm}_input_id"] = _col(sub, "id", np.int64)
            payload[f"{arm}_mean_mw"] = _col(sub, "mean_mw", np.float64)
            payload[f"{arm}_energy_mj"] = _col(sub, "energy_mj", np.float64)
            payload[f"{arm}_comp_ms"] = _col(sub, "comp_ms", np.float64)
            payload[f"{arm}_n_samples"] = _col(sub, "n_samples", np.int64)
            payload[f"{arm}_waveform_ma"] = np.stack([r["waveform_ma"] for r in sub])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp.npz")
    np.savez(tmp, **payload)
    os.replace(tmp, args.out)
    print(f"wrote {args.out} ({blocks * 2} traces/variant)", flush=True)


if __name__ == "__main__":
    main()
