#!/usr/bin/env python3
"""Find the random words of the CSPRNG Core in the trace of a marked kernel and write rules "prng" for the simulator.

A kernel that is built with MASKEDML_ENABLE_HWFIFO=1 marks each 32-bit word with one instruction
(sw/cutlass/mask_stream.cuh):

  IMAD Rd, Rt, 0x6b8e421a, Rt

Up to four words of one basic block become one 128-bit draw, so a block never needs more draws than the simulator
counts.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import sass_to_view as sv  # noqa: E402
import xspec  # noqa: E402
from sass_static_view import RZ, build_static_view  # noqa: E402

HWFIFO_MAGIC = 0x6B8E421A
HWFIFO_OPCODES = frozenset(("IMAD", "IMAD.U32"))


def is_hwfifo_sentinel(inst):
    if inst.opcode not in HWFIFO_OPCODES:
        return False
    if inst.memwidth != 0 or inst.mem_space != 0:
        return False
    if (inst.imm & 0xFFFFFFFF) != HWFIFO_MAGIC:
        return False
    if len(inst.dsts) != 1 or inst.dsts[0] == RZ:
        return False
    if len(inst.srcs) != 2 or inst.srcs[0] == RZ or inst.srcs[0] != inst.srcs[1]:
        return False
    return True


_SASS_FILE_FUNCS_CACHE = {}


def _get_sass_func_guards_map(sass_path):
    import re as _re

    try:
        st = os.stat(sass_path)
        sig = (os.path.abspath(sass_path), st.st_mtime_ns, st.st_size)
    except OSError:
        return None
    cached = _SASS_FILE_FUNCS_CACHE.get(sig)
    if cached is not None:
        return cached
    fn_map = {}
    cur = "__default__"
    cur_g = {}
    fn_map[cur] = cur_g
    nvdis_glob = _re.compile(r"^\s*\.global\s+(\S+)")
    nvdis_lbl = _re.compile(r"^(_Z[A-Za-z0-9_$]+):")
    guard_line = _re.compile(r"^\s*/\*([0-9a-fA-F]{4,})\*/\s+@(!?)(U?P\d|U?PT)\s+")
    with open(sass_path, "r", errors="replace") as f:
        for line in f:
            if "//##" in line:
                continue
            if "@" in line:
                gm_p = guard_line.match(line)
                if gm_p:
                    gname = gm_p.group(3)
                    if gname not in ("PT", "UPT"):
                        cur_g[int(gm_p.group(1), 16)] = (gname, bool(gm_p.group(2)))
                continue
            if "Function :" in line:
                fm = sv._FUNC_RE.match(line)
                if fm:
                    cur = fm.group(1)
                    cur_g = fn_map.setdefault(cur, {})
                continue
            if ".global" in line:
                gm = nvdis_glob.match(line)
                if gm:
                    cur = gm.group(1)
                    cur_g = fn_map.setdefault(cur, {})
                continue
            if line.startswith("_Z"):
                lm = nvdis_lbl.match(line)
                if lm:
                    cur = lm.group(1)
                    cur_g = fn_map.setdefault(cur, {})
                continue
    if len(_SASS_FILE_FUNCS_CACHE) > 32:
        _SASS_FILE_FUNCS_CACHE.clear()
    _SASS_FILE_FUNCS_CACHE[sig] = fn_map
    return fn_map


def _sass_guards(sass_path, kernel_name=None):
    if not sass_path or not os.path.isfile(sass_path):
        return {}
    fn_map = _get_sass_func_guards_map(sass_path)
    if fn_map is not None:
        if kernel_name:
            if kernel_name in fn_map:
                return fn_map[kernel_name]
            for fn, gmap in fn_map.items():
                if kernel_name in fn or fn in kernel_name:
                    return gmap
        if len(fn_map) == 1:
            return next(iter(fn_map.values()))
        merged = {}
        for gmap in fn_map.values():
            merged.update(gmap)
        return merged
    return {}


def detect(view, sass_path=None, claimed_pcs=frozenset()):
    """Find all marks and group them into 128-bit draws."""
    guards = _sass_guards(sass_path, kernel_name=getattr(view, "kernel_name", None))
    sentinels = []
    for pc in view.order:
        inst = view.insts[pc]
        if pc in claimed_pcs:
            continue
        if is_hwfifo_sentinel(inst):
            sentinels.append(pc)

    # only words that every warp draws together
    buckets = collections.defaultdict(list)
    for pc in sentinels:
        bb = view.bb_of.get(pc, -1)
        nf = view.insts[pc].n_fire
        gk = guards.get(pc, None)
        buckets[(bb, nf, gk)].append(pc)

    blocks = []
    for (bb, nf, gk), pcs in sorted(buckets.items(), key=lambda kv: kv[1][0]):
        pcs.sort()
        # up to 4 words of 32 bits
        for off in range(0, len(pcs), 4):
            chunk = pcs[off : off + 4]
            words = len(chunk)
            if words <= 2:
                parts = [chunk]
            else:
                parts = [chunk[:2], chunk[2:]]
            blocks.append(
                {
                    "bb": bb,
                    "n_fire": nf,
                    "guard": gk,
                    "pcs": chunk,
                    "words": words,
                    "parts": parts,
                }
            )

    total_32b = sum(view.insts[pc].n_fire for pc in sentinels)
    exact_128b = (total_32b + 3) // 4
    charged_128b = sum(b["n_fire"] for b in blocks)

    return {
        "sentinels": sentinels,
        "blocks": blocks,
        "total_32b_words_dyn": total_32b,
        "exact_fifo_128b_blocks": exact_128b,
        "charged_128b_ops_dyn": charged_128b,
        "conservative_ok": charged_128b >= exact_128b,
    }


def build_rules(view, res, start_index=0):
    """The rules "prng" of the draws that detect() has found"""
    rules = []
    for bi, blk in enumerate(res["blocks"]):
        idx = start_index + bi
        parts = blk["parts"]
        n_parts = len(parts)
        bb = blk["bb"] if blk["bb"] >= 0 else 0
        words = blk["words"]

        def _part_dsts_srcs(part_pcs):
            dsts = []
            for p in part_pcs:
                d = view.insts[p].dsts[0]
                if d != RZ and d not in dsts:
                    dsts.append(d)
            written_so_far = set()
            srcs = []
            for p in part_pcs:
                s0 = view.insts[p].srcs[0]
                if s0 != RZ and s0 not in written_so_far and s0 not in srcs:
                    srcs.append(s0)
                written_so_far.add(view.insts[p].dsts[0])
            return dsts[: xspec.MAX_DST], srcs[: xspec.MAX_SRC]

        if n_parts == 1:
            part_pcs = parts[0]
            dsts, srcs = _part_dsts_srcs(part_pcs)
            r = xspec.prng_rule(
                label="hwf%03d" % idx,
                lead=min(part_pcs),
                pcs=part_pcs,
                dsts=dsts,
                srcs=srcs,
                rounds=10,
                words=words,
                sig=(0, 0, len(part_pcs)),
                bb=bb,
                ops={"IMAD"},
                part="1/1",
                cls="prng",
            )
            rules.append(r)
        else:
            lab1 = "hwf%03d_p1" % idx
            lab2 = "hwf%03d_p2" % idx
            for pi, (part_pcs, lab, pair_lab) in enumerate(((parts[0], lab1, lab2), (parts[1], lab2, lab1)), 1):
                dsts, srcs = _part_dsts_srcs(part_pcs)
                r = xspec.prng_rule(
                    label=lab,
                    lead=min(part_pcs),
                    pcs=part_pcs,
                    dsts=dsts,
                    srcs=srcs,
                    rounds=10,
                    words=words,
                    sig=(0, 0, len(part_pcs)),
                    bb=bb,
                    ops={"IMAD"},
                    part="%d/2" % pi,
                    pair=pair_lab,
                    cls="prng",
                )
                rules.append(r)
    return rules


def build_audit(view, res, rules):
    unit_leads = [int(r.get("lead"), 16) for r in rules if (r.get("part") or "1/1").startswith("1/")]
    return {
        "kernel": view.kernel_name,
        "n_sentinels_static": len(res["sentinels"]),
        "n_blocks_static": len(res["blocks"]),
        "n_rules": len(rules),
        "total_32b_words_dyn": res["total_32b_words_dyn"],
        "exact_fifo_128b_blocks": res["exact_fifo_128b_blocks"],
        "charged_128b_ops_dyn": res["charged_128b_ops_dyn"],
        "conservative_ok": res["conservative_ok"],
        "unit_calls_dynamic": sum(view.insts[p].n_fire for p in unit_leads if p in view.insts),
        "rules": [r.label for r in rules],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trace", required=True)
    ap.add_argument("--sass", help="SASS listing of the kernel, for the guards")
    ap.add_argument("--base-spec", help="add the rules to this file")
    ap.add_argument("--out", help="output file (.xspec)")
    ap.add_argument("--audit-json", help="write the counts to this file")
    ap.add_argument("--kid", type=int, default=1)
    ap.add_argument("--module", default="unknown")
    a = ap.parse_args(argv)

    view = build_static_view(a.trace)
    if a.base_spec:
        spec = xspec.parse(open(a.base_spec).read())
        claimed = set()
        for r in spec.rules:
            claimed |= r.occupied_pcs()
        start_idx = sum(1 for r in spec.rules if r.kind == "prng")
    else:
        spec = xspec.XSpec(xspec.kernel_line(view, a.module, "ptxas", kid=a.kid))
        claimed = set()
        start_idx = 0

    res = detect(view, sass_path=a.sass, claimed_pcs=claimed)
    assert res["conservative_ok"], "HwFifo undercharge: %d < %d" % (
        res["charged_128b_ops_dyn"],
        res["exact_fifo_128b_blocks"],
    )
    rules = build_rules(view, res, start_index=start_idx)
    for r in rules:
        spec.add_rule(r)
    text = xspec.write(spec, header_comments=["detect_hwfifo.py; (latency, cycles per instruction): PRNG=(44,32)"])
    xspec.validate(xspec.parse(text), view=view)
    audit = build_audit(view, res, rules)

    if a.out:
        with open(a.out, "w") as fh:
            fh.write(text)
    else:
        print(text, end="")

    if a.audit_json:
        with open(a.audit_json, "w") as fh:
            json.dump(audit, fh, indent=2, sort_keys=True)

    print(
        "HWFIFO %s: %d sentinels -> %d blocks (%d rules), 32b_dyn=%d, "
        "charged_128b=%d >= exact_128b=%d"
        % (
            view.kernel_name[:60],
            audit["n_sentinels_static"],
            audit["n_blocks_static"],
            len(rules),
            audit["total_32b_words_dyn"],
            audit["charged_128b_ops_dyn"],
            audit["exact_fifo_128b_blocks"],
        ),
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
