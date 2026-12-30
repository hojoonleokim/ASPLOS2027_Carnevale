#!/usr/bin/env python3
"""Find our instructions in the trace of a marked kernel and write the rewrite rules (xspec) for the simulator.

A kernel that is built with MASKEDML_ENABLE_HW_LOWERING=1 marks them with IMAD instructions that multiply by fixed
constants (sw/cutlass/mask_stream.cuh). The first constant marks the intermediate value, the second the low 32 bits
of the result, the third the high 32 bits:

  0x6b8e421a                          one 32-bit word from the CSPRNG Core (detect_hwfifo.py)
  0x5c3a71d3, 0x5c3a71d4, 0x5c3a71d5  MaskStep
  0x5d4b82e5, 0x5d4b82e6, 0x5d4b82e7  MaskAnd
  0x5e5c93f7, 0x5e5c93f8, 0x5e5c93f9  MaskMul
  0x5f6da419, 0x5f6da41a, 0x5f6da41b  MaskTrunc
  0x607eb52b, 0x607eb52c, 0x607eb52d  B2A1

The two or three marks of one 64-bit instruction are found through their registers and become one rule "fuse64".
No other instruction is changed.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import detect_hwfifo as dh  # noqa: E402
import xspec  # noqa: E402
from sass_static_view import (  # noqa: E402
    RZ,
    TRACE_MEM_ACCESS_LOAD,
    TRACE_MEM_ACCESS_STORE,
    build_static_view,
)

# marks: LO = intermediate value, HI = low word, MIX = high word
HW_MASKSTEP_LO = 0x5C3A71D3
HW_MASKSTEP_HI = 0x5C3A71D4
HW_MASKSTEP_MIX = 0x5C3A71D5

HW_MASKAND_LO = 0x5D4B82E5
HW_MASKAND_HI = 0x5D4B82E6
HW_MASKAND_MIX = 0x5D4B82E7

HW_MASKMUL_LO = 0x5E5C93F7
HW_MASKMUL_HI = 0x5E5C93F8
HW_MASKMUL_MIX = 0x5E5C93F9

HW_MASKTRUNC_LO = 0x5F6DA419
HW_MASKTRUNC_HI = 0x5F6DA41A
HW_MASKTRUNC_MIX = 0x5F6DA41B

HW_B2A1_LO = 0x607EB52B
HW_B2A1_HI = 0x607EB52C
HW_B2A1_MIX = 0x607EB52D


# kind -> (role, class, unit, name, constants)
GADGET_KIND_SPECS = {
    "HW_MASKSTEP": (
        "WTREESTEP",
        "hwl_maskstep",
        "LOGIC",
        "hwlower64_maskstep",
        (HW_MASKSTEP_LO, HW_MASKSTEP_HI, HW_MASKSTEP_MIX),
    ),
    "HW_MASKAND": (
        "MSKAND",
        "hwl_maskand",
        "LOGIC",
        "hwlower64_maskand",
        (HW_MASKAND_LO, HW_MASKAND_HI, HW_MASKAND_MIX),
    ),
    "HW_MASKMUL": (
        "MASKMUL",
        "hwl_maskmul",
        "MASKMUL",
        "hwlower64_maskmul",
        (HW_MASKMUL_LO, HW_MASKMUL_HI, HW_MASKMUL_MIX),
    ),
    "HW_MASKTRUNC": (
        "MASKMUL",
        "hwl_trunc",
        "MASKMUL",
        "hwlower64_masktrunc",
        (HW_MASKTRUNC_LO, HW_MASKTRUNC_HI, HW_MASKTRUNC_MIX),
    ),
    "HW_B2A1": ("B2A64", "hwl_b2a1", "MASKMUL", "hwlower64_b2a1", (HW_B2A1_LO, HW_B2A1_HI, HW_B2A1_MIX)),
}

GADGET_KIND_ORDER = ("HW_MASKSTEP", "HW_MASKAND", "HW_MASKMUL", "HW_MASKTRUNC", "HW_B2A1")

# constant -> (kind, role, unit, name, slot, class)
GADGET_SENTINELS = {}
for _kind, (_role, _cls, _unit, _prov, (_lo, _hi, _mix)) in GADGET_KIND_SPECS.items():
    GADGET_SENTINELS[_lo] = (_kind, _role, _unit, _prov, "LO", _cls)
    GADGET_SENTINELS[_hi] = (_kind, _role, _unit, _prov, "HI", _cls)
    GADGET_SENTINELS[_mix] = (_kind, _role, _unit, _prov, "MIX", _cls)

ALLOWED_HWLOWER_HEADERS = frozenset(
    (
        "mask_stream.cuh",
        "pini_core.cuh",
        "pini_binary.cuh",
        "pini_ltz.cuh",
        "trunc_ts.cuh",
        "pini_short.cuh",
    )
)

_NVDIS_FILE_RE = re.compile(
    r'//##\s*File\s+"([^"]+)"\s*,\s*line\s+(\d+)(?:\s+inlined\s+at\s+"([^"]+)"\s*,\s*line\s+(\d+))?'
)
_SASS_PC_RE = re.compile(r"/\*\s*([0-9a-fA-F]+)\s*\*/")
_FUNC_HDR_RE = re.compile(r'^(?:\.section\s+\.text\.([^\s,"]+)|\.global\s+(\S+)|Function\s*:\s*(\S+))')
_NONTEXT_SEC_RE = re.compile(r"^\.section\s+(?!\.text\.)")


def is_hwlower_gadget_sentinel(inst):
    if inst.opcode not in dh.HWFIFO_OPCODES:
        return False
    if inst.memwidth != 0 or inst.mem_space != 0:
        return False
    if (inst.imm & 0xFFFFFFFF) not in GADGET_SENTINELS:
        return False
    if len(inst.dsts) != 1 or inst.dsts[0] == RZ:
        return False
    if len(inst.srcs) < 1:
        return False
    return True


def _parse_lineinfo_by_func(lineinfo_text, allowed_headers=ALLOWED_HWLOWER_HEADERS):
    by_func = {}
    cur_func = "__default__"
    cur_map = by_func.setdefault(cur_func, {})
    cur_inlined = []
    cur_plain = []
    in_loc_block = False
    in_text = True

    for raw in lineinfo_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _NONTEXT_SEC_RE.match(line):
            in_text = False
            cur_inlined, cur_plain, in_loc_block = [], [], False
            continue
        if line.startswith("//-----"):
            cur_inlined, cur_plain, in_loc_block = [], [], False
            continue
        mh = _FUNC_HDR_RE.match(line)
        if mh:
            fname = mh.group(1) or mh.group(2) or mh.group(3)
            cur_func = fname
            cur_map = by_func.setdefault(cur_func, {})
            cur_inlined, cur_plain, in_loc_block = [], [], False
            in_text = True
            continue
        if not in_text:
            continue
        mf = _NVDIS_FILE_RE.search(line)
        if mf:
            if not in_loc_block:
                cur_inlined, cur_plain = [], []
                in_loc_block = True
            fpath, fline = mf.group(1), int(mf.group(2))
            if mf.group(3):
                cur_inlined.append((fpath, fline, mf.group(3), int(mf.group(4))))
            else:
                cur_plain.append((fpath, fline))
            continue
        mp = _SASS_PC_RE.search(line)
        if mp:
            in_loc_block = False
            pc = int(mp.group(1), 16)
            if cur_inlined:
                origin_path, origin_line = cur_inlined[0][0], cur_inlined[0][1]
                chain = ["%s:%d" % (os.path.basename(p), ln) for (p, ln, _, _) in cur_inlined] + [
                    "%s:%d" % (os.path.basename(p), ln) for (p, ln) in cur_plain
                ]
            elif cur_plain:
                origin_path, origin_line = cur_plain[-1]
                chain = ["%s:%d" % (os.path.basename(p), ln) for (p, ln) in cur_plain]
            else:
                origin_path, origin_line, chain = None, None, []
            base = os.path.basename(origin_path) if origin_path else None
            cur_map[pc] = {
                "origin_path": origin_path,
                "origin_file": base,
                "origin_line": origin_line,
                "call_chain": chain,
                "allowed": bool(base and base in allowed_headers),
            }
    non_empty = {k: v for k, v in by_func.items() if v}
    return non_empty or by_func


def _parse_lineinfo_sticky(lineinfo_text, allowed_headers=ALLOWED_HWLOWER_HEADERS, kernel_name=None):
    by_func = _parse_lineinfo_by_func(lineinfo_text, allowed_headers=allowed_headers)
    if not by_func:
        return {}
    if len(by_func) == 1:
        only_name, only_map = next(iter(by_func.items()))
        if kernel_name and only_name != "__default__":
            if kernel_name == only_name or kernel_name in only_name or only_name in kernel_name:
                return only_map
            return {}
        return only_map
    if not kernel_name:
        return {}
    if kernel_name in by_func:
        return by_func[kernel_name]
    hits = [v for k, v in by_func.items() if kernel_name in k or k in kernel_name]
    if len(hits) == 1:
        return hits[0]
    return {}


def verify_lineinfo_provenance(sentinel_pcs, lineinfo_text, allowed_headers=ALLOWED_HWLOWER_HEADERS, kernel_name=None):
    """Check that all marks come from the headers in allowed_headers."""
    pc_map = _parse_lineinfo_sticky(lineinfo_text, allowed_headers=allowed_headers, kernel_name=kernel_name)
    per_pc = {}
    violations = []
    in_allowed = 0
    for pc in sorted(sentinel_pcs):
        info = pc_map.get(pc)
        if info is None or not info["origin_file"]:
            per_pc["0x%x" % pc] = {"origin_file": None, "allowed": False, "reason": "missing_lineinfo"}
            violations.append({"pc": "0x%x" % pc, "origin_file": None, "reason": "missing_lineinfo"})
        else:
            per_pc["0x%x" % pc] = info
            if info["allowed"]:
                in_allowed += 1
            else:
                violations.append(
                    {
                        "pc": "0x%x" % pc,
                        "origin_file": info["origin_file"],
                        "origin_line": info["origin_line"],
                        "call_chain": info["call_chain"],
                        "reason": "unauthorized_header",
                    }
                )
    total = len(sentinel_pcs)
    return {
        "checked": True,
        "total_sentinels": total,
        "in_allowed_headers": in_allowed,
        "pct_allowed": round(100.0 * in_allowed / float(total), 4) if total > 0 else 100.0,
        "all_ok": (len(violations) == 0),
        "violations": violations,
        "allowed_headers": sorted(allowed_headers),
        "per_pc": per_pc,
    }


def _build_bb_defuse(view, bb_pcs):
    last_writer = {}
    src_defs = {}
    succ = collections.defaultdict(set)
    pair64_load_pairs = set()
    pair64_store_pairs = set()

    for idx, pc in enumerate(bb_pcs):
        inst = view.insts[pc]
        defs_here = []
        for r in inst.srcs:
            if r == RZ:
                continue
            w = last_writer.get(r)
            defs_here.append((r, w))
            if w is not None:
                succ[w].add(pc)
        src_defs[pc] = defs_here

        if inst.memwidth >= 8 and (inst.mem_access_flags & TRACE_MEM_ACCESS_STORE):
            n_words = inst.memwidth // 4
            for s in inst.srcs:
                if s != RZ and (s % 2 == 0):
                    for off in range(0, max(2, n_words), 2):
                        w0 = last_writer.get(s + off)
                        w1 = last_writer.get(s + off + 1)
                        if w0 is not None and w1 is not None and w0 != w1:
                            pair64_store_pairs.add((w0, w1))

        if ".X" in inst.opcode and idx > 0:
            prev_pc = bb_pcs[idx - 1]
            prev_inst = view.insts[prev_pc]
            if prev_inst.base == inst.base and ".X" not in prev_inst.opcode:
                for r_lo, w_lo in src_defs.get(prev_pc, ()):
                    for r_hi, w_hi in defs_here:
                        if w_lo is not None and w_hi is not None and w_lo != w_hi:
                            if r_lo % 2 == 0 and r_hi == r_lo + 1:
                                pair64_store_pairs.add((w_lo, w_hi))

        dregs = inst.def_regs()
        if inst.memwidth >= 8 and (inst.mem_access_flags & TRACE_MEM_ACCESS_LOAD):
            for k in range(0, len(dregs) - 1, 2):
                pair64_load_pairs.add((pc, dregs[k], dregs[k + 1]))

        for d in dregs:
            if d != RZ:
                last_writer[d] = pc

    return src_defs, succ, pair64_load_pairs, pair64_store_pairs


def _compute_reachability(nodes, succ):
    reach = {}
    memo = {}

    def _dfs(u):
        if u in memo:
            return memo[u]
        vis = set()
        stack = list(succ.get(u, ()))
        while stack:
            v = stack.pop()
            if v in vis:
                continue
            vis.add(v)
            for w in succ.get(v, ()):
                if w not in vis:
                    stack.append(w)
        memo[u] = vis
        return vis

    for n in nodes:
        reach[n] = _dfs(n)
    return reach


def _compute_dag_depths(item_ids, edges_pred):
    depth = {}

    def _d(u):
        if u in depth:
            return depth[u]
        ps = edges_pred.get(u)
        if not ps:
            depth[u] = 0
        else:
            depth[u] = 1 + max(_d(p) for p in ps)
        return depth[u]

    for u in item_ids:
        _d(u)
    return depth


def _group_bucket_hwlower64(view, kind, bucket_pcs, bb_pcs):
    role, cls, unit, prov, _ = GADGET_KIND_SPECS[kind]
    src_defs, succ, pair64_loads, pair64_stores = _build_bb_defuse(view, bb_pcs)

    lo_pcs = []
    hi_pcs = []
    mix_pcs = []
    for pc in sorted(bucket_pcs):
        slot = GADGET_SENTINELS[view.insts[pc].imm & 0xFFFFFFFF][4]
        if slot == "LO":
            lo_pcs.append(pc)
        elif slot == "HI":
            hi_pcs.append(pc)
        else:
            mix_pcs.append(pc)

    lo_set = set(lo_pcs)
    # the first source of the high word is the intermediate value
    chains = []
    chain_by_lo = {}
    chain_by_mix = {}
    used_lo = set()
    unpaired = []

    for mpc in mix_pcs:
        minst = view.insts[mpc]
        defs = src_defs.get(mpc, [])
        matched_lo = None
        t_reg = None
        if defs:
            r0, w0 = defs[0]
            if w0 in lo_set and w0 not in used_lo:
                matched_lo, t_reg = w0, r0
        if matched_lo is None:
            for r, w in defs[1:]:
                if w in lo_set and w not in used_lo:
                    matched_lo, t_reg = w, r
                    break
        if matched_lo is None:
            unpaired.append({"pc": mpc, "kind": kind, "slot": "MIX", "reason": "no_lo_def_for_mix"})
            continue
        used_lo.add(matched_lo)
        ch = {
            "lo": matched_lo,
            "mix": mpc,
            "hi": None,
            "t_reg": t_reg,
            "d_lo": minst.dsts[0],
            "d_hi": None,
            "pattern": "matched_lo_mix",
        }
        chains.append(ch)
        chain_by_lo[matched_lo] = ch
        chain_by_mix[mpc] = ch

    # the first source of the low word is the intermediate value or the high word
    free_his = []
    for hpc in hi_pcs:
        hinst = view.insts[hpc]
        defs = src_defs.get(hpc, [])
        w0 = defs[0][1] if defs else None
        r0 = defs[0][0] if defs else None
        if w0 in chain_by_mix and chain_by_mix[w0]["hi"] is None:
            ch = chain_by_mix[w0]
            if hinst.dsts[0] != ch["d_lo"]:
                ch["hi"] = hpc
                ch["d_hi"] = hinst.dsts[0]
                ch["pattern"] = "chained_mix_hi"
                continue
        if w0 in chain_by_lo and chain_by_lo[w0]["hi"] is None:
            ch = chain_by_lo[w0]
            ch["hi"] = hpc
            ch["d_hi"] = hinst.dsts[0]
            ch["pattern"] = "chained" if hinst.dsts[0] != ch["d_lo"] else "chained_reg_reuse"
            continue
        if w0 in lo_set and w0 not in used_lo:
            # the compiler has removed the high word
            used_lo.add(w0)
            ch = {
                "lo": w0,
                "mix": None,
                "hi": hpc,
                "t_reg": r0,
                "d_lo": None,
                "d_hi": hinst.dsts[0],
                "pattern": "chained_hi_only",
            }
            chains.append(ch)
            chain_by_lo[w0] = ch
            continue
        free_his.append(hpc)

    # low words without a common register: use order, depth, and common inputs and outputs
    free_lo_idxs = [i for i, c in enumerate(chains) if c["hi"] is None and c["mix"] is not None]
    if free_lo_idxs and free_his:
        all_nodes = set(free_his)
        for i in free_lo_idxs:
            all_nodes.add(chains[i]["lo"])
            all_nodes.add(chains[i]["mix"])
        reach = _compute_reachability(all_nodes, succ)

        l_preds = {i: set() for i in free_lo_idxs}
        for i in free_lo_idxs:
            mix_i = chains[i]["mix"]
            lo_i = chains[i]["lo"]
            ri = reach[mix_i] | reach[lo_i]
            for j in free_lo_idxs:
                if i != j and (chains[j]["lo"] in ri or chains[j]["mix"] in ri):
                    l_preds[j].add(i)
        h_preds = {h: set() for h in free_his}
        for h1 in free_his:
            r1 = reach[h1]
            for h2 in free_his:
                if h1 != h2 and h2 in r1:
                    h_preds[h2].add(h1)

        depth_L = _compute_dag_depths(free_lo_idxs, l_preds)
        depth_H = _compute_dag_depths(free_his, h_preds)

        load_siblings = collections.defaultdict(set)
        for lpc, rlo, rhi in pair64_loads:
            load_siblings[(lpc, rlo)].add((lpc, rhi))
            load_siblings[(lpc, rhi)].add((lpc, rlo))

        l_rank = {}
        by_dl = collections.defaultdict(list)
        for i in sorted(free_lo_idxs, key=lambda idx: chains[idx]["lo"]):
            by_dl[depth_L[i]].append(i)
        for d, lst in by_dl.items():
            for rk, i in enumerate(lst):
                l_rank[i] = rk

        h_rank = {}
        by_dh = collections.defaultdict(list)
        for h in sorted(free_his):
            by_dh[depth_H[h]].append(h)
        for d, lst in by_dh.items():
            for rk, h in enumerate(lst):
                h_rank[h] = rk

        barrier_pcs = set()
        for pc_b in bb_pcs:
            inst_b = view.insts[pc_b]
            if dh.is_hwfifo_sentinel(inst_b):
                barrier_pcs.add(pc_b)

        def _max_barrier_src(member_pc, skip_first_src=False):
            defs_m = src_defs.get(member_pc, ())
            if skip_first_src:
                defs_m = defs_m[1:]
            best = -1
            for _r, w in defs_m:
                if w is None:
                    continue
                if w in barrier_pcs:
                    best = max(best, w)
                for _r2, w2 in src_defs.get(w, ()):
                    if w2 is not None and w2 in barrier_pcs:
                        best = max(best, w2)
            return best

        def _choose_valid_lead(lo_pc, mix_pc, hi_pc):
            members = sorted(p for p in (lo_pc, mix_pc, hi_pc) if p is not None)
            mset = set(members)
            max_b = -1
            if lo_pc is not None:
                max_b = max(max_b, _max_barrier_src(lo_pc, False))
            if mix_pc is not None:
                max_b = max(max_b, _max_barrier_src(mix_pc, True))
            if hi_pc is not None:
                max_b = max(max_b, _max_barrier_src(hi_pc, False))
            min_use = None
            for prod in (mix_pc, hi_pc):
                if prod is None:
                    continue
                for u in succ.get(prod, ()):
                    if u not in mset:
                        if min_use is None or u < min_use:
                            min_use = u
            cands = [m for m in members if m > max_b and (min_use is None or m < min_use)]
            if cands:
                return cands[-1]
            if mix_pc is not None and mix_pc > max_b and (min_use is None or mix_pc < min_use):
                return mix_pc
            if min_use is not None:
                cands2 = [m for m in members if m < min_use]
                if cands2 and max_b < min_use:
                    return cands2[-1]
            return None

        def _is_legal(l_idx, hpc):
            ch = chains[l_idx]
            h_dst = view.insts[hpc].dsts[0]
            if h_dst == ch["d_lo"]:
                return False
            if hpc in reach[ch["lo"]] or hpc in reach[ch["mix"]]:
                return False
            if ch["lo"] in reach[hpc] or ch["mix"] in reach[hpc]:
                return False
            if _choose_valid_lead(ch["lo"], ch["mix"], hpc) is None:
                return False
            return True

        def _base_score(l_idx, hpc):
            ch = chains[l_idx]
            sc = 0.0
            d_lo = ch["d_lo"]
            d_hi = view.insts[hpc].dsts[0]
            lead = min(ch["lo"], ch["mix"], hpc)
            if (ch["mix"], hpc) in pair64_stores:
                sc += 2000.0
            if depth_L[l_idx] == depth_H[hpc]:
                sc += 400.0
            else:
                sc -= 150.0 * abs(depth_L[l_idx] - depth_H[hpc])
            l_in_defs = set((w, r) for (r, w) in src_defs.get(ch["lo"], []) if w is not None)
            h_in_defs = set((w, r) for (r, w) in src_defs.get(hpc, []) if w is not None)
            for item in l_in_defs:
                if load_siblings.get(item, set()) & h_in_defs:
                    sc += 250.0
            if d_lo % 2 == 0 and d_hi == d_lo + 1:
                sc += 60.0
            for _r, w in src_defs.get(hpc, ()):
                if w is not None and w > lead and w not in (ch["lo"], ch["mix"]):
                    sc -= 40.0
            dist_insns = abs(hpc - ch["mix"]) / 16.0
            sc -= 12.0 * dist_insns
            sc -= 2.0 * abs(l_rank[l_idx] - h_rank[hpc])
            return sc

        # matching with the largest weight (successive shortest augmenting paths)
        nL = len(free_lo_idxs)
        nH = len(free_his)
        BIG_BONUS = 1000000.0
        adj = [[] for _ in range(nL)]
        for u, l_idx in enumerate(free_lo_idxs):
            cands_u = []
            mix_pc = chains[l_idx]["mix"]
            for v, hpc in enumerate(free_his):
                if nH > 24 and abs(hpc - mix_pc) > 8192 and (mix_pc, hpc) not in pair64_stores:
                    continue
                if _is_legal(l_idx, hpc):
                    cands_u.append((_base_score(l_idx, hpc), v))
            if not cands_u and nH > 24:
                for v, hpc in enumerate(free_his):
                    if _is_legal(l_idx, hpc):
                        cands_u.append((_base_score(l_idx, hpc), v))
            cands_u.sort(reverse=True)
            for sc_val, v in cands_u[:24]:
                adj[u].append((v, BIG_BONUS + sc_val))

        match_L = [-1] * nL
        match_H = [-1] * nH
        S_NODE = nL + nH
        T_NODE = S_NODE + 1
        N_NODES = T_NODE + 1
        INF = 1e18

        while True:
            dist = [INF] * N_NODES
            prev_n = [-1] * N_NODES
            in_q = [False] * N_NODES
            q = collections.deque()
            dist[S_NODE] = 0.0
            q.append(S_NODE)
            in_q[S_NODE] = True

            while q:
                a_n = q.popleft()
                in_q[a_n] = False
                da = dist[a_n]
                if a_n == S_NODE:
                    for u in range(nL):
                        if match_L[u] == -1 and da < dist[u] - 1e-9:
                            dist[u] = da
                            prev_n[u] = a_n
                            if not in_q[u]:
                                q.append(u)
                                in_q[u] = True
                elif a_n < nL:
                    mu = match_L[a_n]
                    for v, w in adj[a_n]:
                        if v != mu:
                            b_n = nL + v
                            nd = da - w
                            if nd < dist[b_n] - 1e-9:
                                dist[b_n] = nd
                                prev_n[b_n] = a_n
                                if not in_q[b_n]:
                                    q.append(b_n)
                                    in_q[b_n] = True
                elif a_n < nL + nH:
                    v = a_n - nL
                    u = match_H[v]
                    if u == -1:
                        if da < dist[T_NODE] - 1e-9:
                            dist[T_NODE] = da
                            prev_n[T_NODE] = a_n
                    else:
                        w_rev = None
                        for vv, ww in adj[u]:
                            if vv == v:
                                w_rev = ww
                                break
                        if w_rev is not None:
                            nd = da + w_rev
                            if nd < dist[u] - 1e-9:
                                dist[u] = nd
                                prev_n[u] = a_n
                                if not in_q[u]:
                                    q.append(u)
                                    in_q[u] = True

            if dist[T_NODE] >= 0.0 or prev_n[T_NODE] == -1:
                break

            cur = T_NODE
            while cur != S_NODE:
                p_n = prev_n[cur]
                if p_n < nL and nL <= cur < nL + nH:
                    v = cur - nL
                    match_L[p_n] = v
                    match_H[v] = p_n
                cur = p_n

        # swap two pairs if this connects more halves of their inputs
        paired_L = {free_lo_idxs[u]: free_his[v] for u, v in enumerate(match_L) if v != -1}
        paired_H = {hpc: l_idx for l_idx, hpc in paired_L.items()}

        def _couple_score(l_idx, hpc):
            sc = _base_score(l_idx, hpc)
            for pi in l_preds[l_idx]:
                ph = paired_L.get(pi)
                if ph is not None and ph in h_preds[hpc]:
                    sc += 1500.0
            return sc

        for _ in range(4):
            swapped = False
            keys_l = sorted(paired_L.keys(), key=lambda i: chains[i]["lo"])
            for idx_a in range(len(keys_l)):
                la = keys_l[idx_a]
                ha = paired_L[la]
                for idx_b in range(idx_a + 1, len(keys_l)):
                    lb = keys_l[idx_b]
                    hb = paired_L[lb]
                    if _is_legal(la, hb) and _is_legal(lb, ha):
                        cur_sc = _couple_score(la, ha) + _couple_score(lb, hb)
                        new_sc = _couple_score(la, hb) + _couple_score(lb, ha)
                        if new_sc > cur_sc + 1e-6:
                            paired_L[la], paired_L[lb] = hb, ha
                            paired_H[hb], paired_H[ha] = la, lb
                            ha = hb
                            swapped = True
            if not swapped:
                break

        for i, hpc in paired_L.items():
            chains[i]["hi"] = hpc
            chains[i]["d_hi"] = view.insts[hpc].dsts[0]
            chains[i]["pattern"] = "matched"

        for hpc in free_his:
            if hpc not in paired_H:
                if role in xspec.FUSE64_FOLLOW_OPTIONAL:
                    chains.append(
                        {
                            "lo": None,
                            "mix": None,
                            "hi": hpc,
                            "t_reg": None,
                            "d_lo": None,
                            "d_hi": view.insts[hpc].dsts[0],
                            "pattern": "HI_only",
                        }
                    )
                else:
                    unpaired.append({"pc": hpc, "kind": kind, "slot": "HI", "reason": "unpaired_hi_for_role_%s" % role})

    elif free_his:
        for hpc in free_his:
            if role in xspec.FUSE64_FOLLOW_OPTIONAL:
                chains.append(
                    {
                        "lo": None,
                        "mix": None,
                        "hi": hpc,
                        "t_reg": None,
                        "d_lo": None,
                        "d_hi": view.insts[hpc].dsts[0],
                        "pattern": "HI_only",
                    }
                )
            else:
                unpaired.append({"pc": hpc, "kind": kind, "slot": "HI", "reason": "unpaired_hi_no_lo"})

    # intermediate values without a partner
    for lpc in lo_pcs:
        if lpc not in used_lo:
            if role in xspec.FUSE64_FOLLOW_OPTIONAL:
                chains.append(
                    {
                        "lo": lpc,
                        "mix": None,
                        "hi": None,
                        "t_reg": None,
                        "d_lo": view.insts[lpc].dsts[0],
                        "d_hi": None,
                        "pattern": "LO_only",
                    }
                )
            else:
                unpaired.append({"pc": lpc, "kind": kind, "slot": "LO", "reason": "unpaired_lo_for_role_%s" % role})

    # one record for each instruction
    hits = []
    for ch in sorted(chains, key=lambda c: min(p for p in (c["lo"], c["mix"], c["hi"]) if p is not None)):
        pcs = sorted(p for p in (ch["lo"], ch["mix"], ch["hi"]) if p is not None)
        mset = set(pcs)
        # place it at the last member before the first use of a result
        min_use = None
        for prod in (ch["mix"], ch["hi"]):
            if prod is None:
                continue
            for u in succ.get(prod, ()):
                if u not in mset and (min_use is None or u < min_use):
                    min_use = u
        valid_leads = [p for p in pcs if (min_use is None or p < min_use)]
        lead = valid_leads[-1] if valid_leads else pcs[0]
        follow = [p for p in pcs if p != lead]

        dsts = []
        for d in (ch["d_lo"], ch["d_hi"]):
            if d is not None and d != RZ and d not in dsts:
                dsts.append(d)

        # sources from outside
        srcs = []
        if ch["lo"] is not None:
            for s in view.insts[ch["lo"]].srcs:
                if s != RZ and s not in srcs:
                    srcs.append(s)
        if ch["mix"] is not None:
            msrcs = view.insts[ch["mix"]].srcs
            for s in msrcs[1:]:
                if s != RZ and s not in srcs:
                    srcs.append(s)
        if ch["hi"] is not None:
            hsrcs = view.insts[ch["hi"]].srcs
            start_i = 1 if ch["pattern"] in ("chained", "chained_reg_reuse", "chained_mix_hi", "chained_hi_only") else 0
            for s in hsrcs[start_i:]:
                if s != RZ and s not in srcs:
                    srcs.append(s)

        cap_hi = xspec.FUSE64_FOLLOW_CAP
        cap_lo = 0 if role in xspec.FUSE64_FOLLOW_OPTIONAL else 1
        if not (cap_lo <= len(follow) <= cap_hi):
            unpaired.append(
                {
                    "pc": lead,
                    "kind": kind,
                    "slot": ch["pattern"],
                    "reason": "follow_count_%d_outside_%d..%d" % (len(follow), cap_lo, cap_hi),
                }
            )
            continue
        if not (1 <= len(dsts) <= xspec.MAX_DST):
            unpaired.append(
                {
                    "pc": lead,
                    "kind": kind,
                    "slot": ch["pattern"],
                    "reason": "dst_count_%d_outside_1..%d" % (len(dsts), xspec.MAX_DST),
                }
            )
            continue
        if len(srcs) > xspec.MAX_SRC:
            unpaired.append(
                {
                    "pc": lead,
                    "kind": kind,
                    "slot": ch["pattern"],
                    "reason": "src_count_%d_exceeds_%d" % (len(srcs), xspec.MAX_SRC),
                }
            )
            continue

        hits.append(
            {
                "pc": lead,
                "lead": lead,
                "follow": follow,
                "pcs": pcs,
                "lo_pc": ch["lo"],
                "hi_pc": ch["hi"],
                "mix_pc": ch["mix"],
                "pattern": ch["pattern"],
                "kind": kind,
                "role": role,
                "cls": cls,
                "unit": unit,
                "prov": prov,
                "dsts": dsts,
                "srcs": srcs,
                "n_fire": view.insts[lead].n_fire,
            }
        )

    return hits, unpaired


def detect(
    view,
    sass_path=None,
    lineinfo_path=None,
    check_lineinfo=True,
):
    prng_res = dh.detect(view, sass_path=sass_path)
    prng_set = set(prng_res["sentinels"])
    guards = dh._sass_guards(sass_path, kernel_name=getattr(view, "kernel_name", None))

    # basic blocks
    bb_to_pcs = collections.defaultdict(list)
    for pc in view.order:
        bb_to_pcs[view.bb_of.get(pc, -1)].append(pc)

    buckets = collections.defaultdict(list)
    raw_sentinel_pcs = set()
    static_pcs_by_slot = {k: {"LO": 0, "HI": 0, "MIX": 0} for k in GADGET_KIND_ORDER}
    dyn_pcs_by_slot = {k: {"LO": 0, "HI": 0, "MIX": 0} for k in GADGET_KIND_ORDER}

    for pc in view.order:
        if pc in prng_set:
            continue
        inst = view.insts[pc]
        if not is_hwlower_gadget_sentinel(inst):
            continue
        imm32 = inst.imm & 0xFFFFFFFF
        kind, _role, _unit, _prov, slot, _cls = GADGET_SENTINELS[imm32]
        bb = view.bb_of.get(pc, -1)
        gk = guards.get(pc, None)
        buckets[(bb, inst.n_fire, gk, kind)].append(pc)
        raw_sentinel_pcs.add(pc)
        static_pcs_by_slot[kind][slot] += 1
        dyn_pcs_by_slot[kind][slot] += inst.n_fire

    gadget_hits = []
    unpaired_sentinels = []
    for (bb, nf, gk, kind), bpcs in sorted(buckets.items(), key=lambda kv: kv[1][0]):
        hits, unp = _group_bucket_hwlower64(view, kind, bpcs, bb_to_pcs[bb])
        gadget_hits.extend(hits)
        unpaired_sentinels.extend(unp)

    def _writer_between(pc_a, pc_b, regs):
        return any(p for p in view.order if pc_a < p < pc_b and set(view.insts[p].def_regs()) & set(regs))

    # the compiler can move the intermediate value into the block before
    if unpaired_sentinels:
        rem_unp = list(unpaired_sentinels)
        lo_unp = [u for u in rem_unp if u["slot"] == "LO"]
        mix_unp = [u for u in rem_unp if u["slot"] == "MIX"]
        hi_unp = [u for u in rem_unp if u["slot"] == "HI"]

        lo_pool = []
        for u in lo_unp:
            pc = u["pc"]
            inst = view.insts[pc]
            bb_l = view.bb_of.get(pc, -1)
            ldst = inst.dsts[0]
            lo_pool.append((u, pc, bb_l, inst.n_fire, guards.get(pc), u["kind"], ldst))

        used_unp_pcs = set()
        reunited = []
        for um in sorted(mix_unp, key=lambda x: x["pc"]):
            mpc = um["pc"]
            minst = view.insts[mpc]
            if not minst.srcs:
                continue
            t_reg = minst.srcs[0]
            bb_m = view.bb_of.get(mpc, -1)
            mnf = minst.n_fire
            mgk = guards.get(mpc)
            mkind = um["kind"]
            best_lo = None
            for item in lo_pool:
                obj, lpc, bb_l, lnf, lgk, lkind, ldst = item
                if lpc in used_unp_pcs or bb_l == bb_m:
                    continue
                if lkind == mkind and lnf == mnf and lgk == mgk and ldst == t_reg and lpc < mpc:
                    if _writer_between(lpc, mpc, [t_reg]):
                        continue
                    if best_lo is None or lpc > best_lo[1]:
                        best_lo = item
            if best_lo is None:
                continue
            obj, lpc, bb_l, lnf, lgk, lkind, ldst = best_lo
            matched_hi = None
            for uh in sorted(hi_unp, key=lambda x: x["pc"]):
                hpc = uh["pc"]
                if hpc in used_unp_pcs:
                    continue
                hinst = view.insts[hpc]
                bb_h = view.bb_of.get(hpc, -1)
                if (
                    uh["kind"] == mkind
                    and hinst.n_fire == mnf
                    and guards.get(hpc) == mgk
                    and hpc > lpc
                    and bb_h != bb_l
                    and not _writer_between(lpc, hpc, [t_reg])
                    and hinst.srcs
                    and hinst.srcs[0] == t_reg
                    and hinst.dsts[0] != minst.dsts[0]
                ):
                    matched_hi = hpc
                    break
            role, cls, unit, prov, _ = GADGET_KIND_SPECS[mkind]
            pcs = sorted(p for p in (lpc, mpc, matched_hi) if p is not None)
            lead = mpc if matched_hi is None else max(mpc, matched_hi)
            follow = [p for p in pcs if p != lead]
            dsts = [minst.dsts[0]]
            if matched_hi is not None and view.insts[matched_hi].dsts[0] not in dsts:
                dsts.append(view.insts[matched_hi].dsts[0])
            srcs = []
            for s in view.insts[lpc].srcs:
                if s != RZ and s not in srcs:
                    srcs.append(s)
            for s in minst.srcs[1:]:
                if s != RZ and s not in srcs:
                    srcs.append(s)
            if matched_hi is not None:
                for s in view.insts[matched_hi].srcs[1:]:
                    if s != RZ and s not in srcs:
                        srcs.append(s)
            if len(srcs) <= xspec.MAX_SRC and 1 <= len(dsts) <= xspec.MAX_DST:
                used_unp_pcs.update(pcs)
                reunited.append(
                    {
                        "pc": lead,
                        "lead": lead,
                        "follow": follow,
                        "pcs": pcs,
                        "lo_pc": lpc,
                        "hi_pc": matched_hi,
                        "mix_pc": mpc,
                        "pattern": "chained_xbb" if matched_hi is not None else "matched_lo_mix_xbb",
                        "kind": mkind,
                        "role": role,
                        "cls": cls,
                        "unit": unit,
                        "prov": prov,
                        "dsts": dsts,
                        "srcs": srcs,
                        "n_fire": mnf,
                    }
                )
        gadget_hits.extend(reunited)
        unpaired_sentinels = [u for u in rem_unp if u["pc"] not in used_unp_pcs]

        # or the low word into a block behind
        rem_hi_unp = [u for u in unpaired_sentinels if u["slot"] == "HI"]
        if rem_hi_unp:
            paired_hi_pcs = set()
            open_hits = [
                h
                for h in gadget_hits
                if h.get("hi_pc") is None and h.get("lo_pc") is not None and h.get("mix_pc") is not None
            ]
            for uh in sorted(rem_hi_unp, key=lambda x: x["pc"]):
                hpc = uh["pc"]
                hinst = view.insts[hpc]
                hnf = hinst.n_fire
                hgk = guards.get(hpc)
                hkind = uh["kind"]
                hdst = hinst.dsts[0]
                best_h = None
                best_dist = None
                for h in open_hits:
                    if h.get("hi_pc") is not None:
                        continue
                    if h["kind"] != hkind or h["n_fire"] != hnf:
                        continue
                    if guards.get(h["lead"]) != hgk or _writer_between(h["lead"], hpc, hinst.srcs):
                        continue
                    if hdst in h["dsts"] or len(h["dsts"]) >= xspec.MAX_DST:
                        continue
                    comb_srcs = list(h["srcs"])
                    for s in hinst.srcs:
                        if s != RZ and s not in comb_srcs:
                            comb_srcs.append(s)
                    if len(comb_srcs) > xspec.MAX_SRC:
                        continue
                    if len(h["follow"]) + 1 > xspec.FUSE64_FOLLOW_CAP:
                        continue
                    dist = abs(hpc - h["mix_pc"]) + (0 if h["mix_pc"] < hpc else 100000)
                    if best_dist is None or dist < best_dist:
                        best_dist = dist
                        best_h = (h, comb_srcs)
                if best_h is not None:
                    h, comb_srcs = best_h
                    h["hi_pc"] = hpc
                    h["pcs"] = sorted(h["pcs"] + [hpc])
                    h["follow"] = sorted(p for p in h["pcs"] if p != h["lead"])
                    h["dsts"] = h["dsts"] + [hdst]
                    h["srcs"] = comb_srcs
                    h["pattern"] = "matched_xbb"
                    paired_hi_pcs.add(hpc)
            if paired_hi_pcs:
                unpaired_sentinels = [u for u in unpaired_sentinels if u["pc"] not in paired_hi_pcs]

    # BSSY ends a basic block, so the last part can stand behind it
    if unpaired_sentinels:

        def _first_use(pc_d, reg, skip):
            for p in view.order:
                if p > pc_d and p not in skip:
                    if reg in view.insts[p].srcs:
                        return p
                    if reg in view.insts[p].def_regs():
                        return None
            return None

        done = set()
        for um in [u for u in unpaired_sentinels if u["slot"] == "MIX"]:
            mpc = um["pc"]
            mi = view.insts[mpc]
            c = []
            for h in gadget_hits:
                if (
                    h.get("pattern") == "chained_hi_only"
                    and h["mix_pc"] is None
                    and h["kind"] == um["kind"]
                    and h["n_fire"] == mi.n_fire
                    and guards.get(h["lo_pc"]) == guards.get(mpc)
                    and h["hi_pc"] < mpc
                    and mi.srcs
                    and mi.srcs[0] == view.insts[h["lo_pc"]].dsts[0]
                    and mi.dsts[0] not in h["dsts"]
                    and not _writer_between(h["lo_pc"], mpc, [mi.srcs[0]])
                ):
                    c.append(h)
            if len(c) != 1:
                continue
            h = c[0]
            pcs = sorted(h["pcs"] + [mpc])
            use = _first_use(h["hi_pc"], h["dsts"][0], pcs)
            if use is None or use > mpc:
                lead = mpc
            elif not _writer_between(h["hi_pc"], mpc, mi.srcs[1:]):
                lead = h["hi_pc"]
            else:
                continue
            srcs = h["srcs"] + [r for r in mi.srcs[1:] if r != RZ and r not in h["srcs"]]
            if len(srcs) > xspec.MAX_SRC or len(h["dsts"]) + 1 > xspec.MAX_DST:
                continue
            h.update(
                pc=lead,
                lead=lead,
                pcs=pcs,
                follow=[p for p in pcs if p != lead],
                mix_pc=mpc,
                dsts=[mi.dsts[0]] + h["dsts"],
                srcs=srcs,
                pattern="chained_mix_xbb",
            )
            done.add(mpc)
        for uh in [u for u in unpaired_sentinels if u["slot"] == "HI"]:
            hpc = uh["pc"]
            hi = view.insts[hpc]
            c = []
            for ul in [u for u in unpaired_sentinels if u["slot"] == "LO" and u["pc"] not in done]:
                li = view.insts[ul["pc"]]
                if (
                    ul["kind"] == uh["kind"]
                    and li.n_fire == hi.n_fire
                    and guards.get(ul["pc"]) == guards.get(hpc)
                    and ul["pc"] < hpc
                    and hi.srcs
                    and hi.srcs[0] == li.dsts[0]
                    and not _writer_between(ul["pc"], hpc, [li.dsts[0]])
                ):
                    c.append(ul["pc"])
            if len(c) != 1:
                continue
            lpc = c[0]
            role, cls, unit, prov, _ = GADGET_KIND_SPECS[uh["kind"]]
            srcs = []
            for r in list(view.insts[lpc].srcs) + list(hi.srcs[1:]):
                if r != RZ and r not in srcs:
                    srcs.append(r)
            if len(srcs) > xspec.MAX_SRC:
                continue
            gadget_hits.append(
                dict(
                    pc=hpc,
                    lead=hpc,
                    follow=[lpc],
                    pcs=[lpc, hpc],
                    lo_pc=lpc,
                    hi_pc=hpc,
                    mix_pc=None,
                    pattern="chained_hi_only_xbb",
                    kind=uh["kind"],
                    role=role,
                    cls=cls,
                    unit=unit,
                    prov=prov,
                    dsts=[hi.dsts[0]],
                    srcs=srcs,
                    n_fire=hi.n_fire,
                )
            )
            done |= {lpc, hpc}
        unpaired_sentinels = [u for u in unpaired_sentinels if u["pc"] not in done]

    gadget_hits.sort(key=lambda h: h["lead"])

    static_by_kind = collections.Counter()
    dyn_by_kind = collections.Counter()
    for h in gadget_hits:
        static_by_kind[h["kind"]] += 1
        dyn_by_kind[h["kind"]] += h["n_fire"]

    all_sentinel_pcs = sorted(prng_set | raw_sentinel_pcs)
    lineinfo_res = {"checked": False, "all_ok": None, "total_sentinels": len(all_sentinel_pcs)}
    li_file = (lineinfo_path or sass_path) if check_lineinfo else None
    if li_file and os.path.isfile(li_file):
        li_txt = open(li_file, errors="replace").read()
        if "//## File" in li_txt:
            lineinfo_res = verify_lineinfo_provenance(
                all_sentinel_pcs,
                li_txt,
                kernel_name=view.kernel_name,
            )

    expected_wtreestep = dyn_by_kind["HW_MASKSTEP"]
    expected_mskand = dyn_by_kind["HW_MASKAND"]
    expected_logic = expected_wtreestep + expected_mskand
    expected_b2a = dyn_by_kind["HW_B2A1"]
    expected_maskmul = dyn_by_kind["HW_MASKMUL"] + dyn_by_kind["HW_MASKTRUNC"] + expected_b2a

    return {
        "prng": prng_res,
        "gadgets": gadget_hits,
        "unpaired_sentinels": unpaired_sentinels,
        "all_sentinel_pcs": all_sentinel_pcs,
        "static_by_kind": {
            "HW_PRNG_PULL": len(prng_res["sentinels"]),
            "HW_MASKSTEP": static_by_kind["HW_MASKSTEP"],
            "HW_MASKAND": static_by_kind["HW_MASKAND"],
            "HW_MASKMUL": static_by_kind["HW_MASKMUL"],
            "HW_MASKTRUNC": static_by_kind["HW_MASKTRUNC"],
            "HW_B2A1": static_by_kind["HW_B2A1"],
        },
        "static_pcs_by_slot": static_pcs_by_slot,
        "dyn_pcs_by_slot": dyn_pcs_by_slot,
        "dyn_by_kind": {
            "HW_PRNG_PULL": prng_res["total_32b_words_dyn"],
            "HW_MASKSTEP": dyn_by_kind["HW_MASKSTEP"],
            "HW_MASKAND": dyn_by_kind["HW_MASKAND"],
            "HW_MASKMUL": dyn_by_kind["HW_MASKMUL"],
            "HW_MASKTRUNC": dyn_by_kind["HW_MASKTRUNC"],
            "HW_B2A1": dyn_by_kind["HW_B2A1"],
        },
        "expected_unit_ops_dyn": {
            "PRNG_128b": prng_res["charged_128b_ops_dyn"],
            "PRNG_128b_exact_min": prng_res["exact_fifo_128b_blocks"],
            "LOGIC": expected_logic,
            "WTREESTEP": expected_wtreestep,
            "MSKAND": expected_mskand,
            "MASKMUL": expected_maskmul,
            "B2A64": expected_b2a,
        },
        "lineinfo_provenance": lineinfo_res,
    }


def build_rules(view, res, kid=0):
    prng_rules = dh.build_rules(view, res["prng"], start_index=0)
    fuse_rules = []
    prefix = "hwl%d" % (int(kid) % 1000)
    for gi, h in enumerate(res["gadgets"]):
        toks = [
            ("label", "%sg%d" % (prefix, gi)),
            ("class", h["cls"]),
            ("role", h["role"]),
            ("lead", "0x%x" % h["lead"]),
        ]
        if h["follow"]:
            toks.append(("follow", ",".join("0x%x" % p for p in h["follow"])))
        toks.append(("dsts", ",".join("R%d" % d for d in h["dsts"])))
        if h["srcs"]:
            toks.append(("srcs", ",".join("R%d" % s for s in h["srcs"])))
        toks.append(("prov", h["prov"]))
        toks.append(("action", "fuse64"))
        fuse_rules.append(xspec.Rule("fuse64", toks))
    return prng_rules, fuse_rules


def build_audit(view, res, prng_rules, fuse_rules):
    prng_aud = dh.build_audit(view, res["prng"], prng_rules)
    patterns = collections.Counter(h["pattern"] for h in res["gadgets"])
    two_dst_rules = sum(1 for h in res["gadgets"] if len(h["dsts"]) == 2)
    return {
        "kernel": view.kernel_name,
        "fp": "%016x" % view.fingerprint,
        "insts": view.n_insts,
        "nregs": view.nregs,
        "n_prng_rules": len(prng_rules),
        "n_fuse64_rules": len(fuse_rules),
        "n_fuse64_2dst_rules": two_dst_rules,
        "unpaired_sentinels": res["unpaired_sentinels"],
        "patterns": dict(sorted(patterns.items())),
        "static_by_kind": res["static_by_kind"],
        "static_pcs_by_slot": res["static_pcs_by_slot"],
        "dyn_pcs_by_slot": res["dyn_pcs_by_slot"],
        "dyn_by_kind": res["dyn_by_kind"],
        "expected_unit_ops_dyn": res["expected_unit_ops_dyn"],
        "exact_fifo_128b_blocks": prng_aud["exact_fifo_128b_blocks"],
        "charged_128b_ops_dyn": prng_aud["charged_128b_ops_dyn"],
        "conservative_ok": prng_aud["conservative_ok"],
        "prng_audit": prng_aud,
        "lineinfo_provenance": res["lineinfo_provenance"],
    }


def write_hwlower_spec(
    spec_out_path,
    trace,
    kid=0,
    module="ptxas",
    sass_path=None,
    lineinfo_path=None,
):
    view = build_static_view(trace)
    res = detect(view, sass_path=sass_path, lineinfo_path=lineinfo_path)
    if not res["prng"]["conservative_ok"]:
        return {"status": "UNDERCHARGED"}
    if res["unpaired_sentinels"]:
        return {"status": "UNPAIRED_SENTINELS", "unpaired_sentinels": res["unpaired_sentinels"]}

    prng_rules, fuse_rules = build_rules(view, res, kid=kid)
    spec = xspec.XSpec(xspec.kernel_line(view, module, "ptxas", kid=kid))
    for r in prng_rules:
        spec.add_rule(r)
    for r in fuse_rules:
        spec.add_rule(r)
    xspec.validate(spec, view=view)

    hdr_comments = [
        "detect_hwlower.py; (latency, cycles per instruction): LOGIC=(4,2), PRNG=(44,32), MASKMUL=(12,8)",
    ]
    text = xspec.write(spec, header_comments=hdr_comments)
    os.makedirs(os.path.dirname(os.path.abspath(spec_out_path)), exist_ok=True)
    open(spec_out_path, "w").write(text)

    audit = build_audit(view, res, prng_rules, fuse_rules)
    aud_path = (spec_out_path[:-6] if spec_out_path.endswith(".xspec") else spec_out_path) + ".hwlower.json"
    json.dump(audit, open(aud_path, "w"), indent=2, sort_keys=True)

    return {
        "status": "OK",
        "spec_path": spec_out_path,
        "audit_path": aud_path,
        "n_prng_rules": len(prng_rules),
        "n_fuse64_rules": len(fuse_rules),
        "n_fuse64_2dst_rules": audit["n_fuse64_2dst_rules"],
        "unpaired_sentinels": [],
        "static_by_kind": audit["static_by_kind"],
        "static_pcs_by_slot": audit["static_pcs_by_slot"],
        "dyn_by_kind": audit["dyn_by_kind"],
        "expected_unit_ops_dyn": audit["expected_unit_ops_dyn"],
        "lineinfo_provenance": audit["lineinfo_provenance"],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("trace", help="trace of a marked kernel (.traceg or .traceg.xz)")
    ap.add_argument("--out", required=True, help="output file (.xspec)")
    ap.add_argument("--sass", default=None, help="SASS listing of the kernel, for the guards")
    ap.add_argument(
        "--lineinfo", default=None, help="listing of nvdisasm -gi: checks that all marks come from our headers"
    )
    ap.add_argument("--kid", type=int, default=0)
    ap.add_argument("--module", default="ptxas")
    a = ap.parse_args(argv)

    rep = write_hwlower_spec(
        a.out,
        a.trace,
        kid=a.kid,
        module=a.module,
        sass_path=a.sass,
        lineinfo_path=a.lineinfo,
    )
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0 if rep.get("status") == "OK" else 1


if __name__ == "__main__":
    sys.exit(main())
