#!/usr/bin/env python3
"""Static view of a kernel from its SASS listing (cuobjdump or nvdisasm), without a trace.

The instructions get the fields that the tracer would have written:
  - operand 0 is the destination if it is a vector register; all later vector registers are sources, in this order
    (RZ is 255);
  - the base register of an address is a source, or 0 without one;
  - uniform registers, predicates, and constants are left out;
  - imm is the last immediate operand.

usage: sass_to_view.py <module.sass> --list
       sass_to_view.py <module.sass> --func <name>
       sass_to_view.py <module.sass> --regress <trace.traceg.xz> [--max-warps N]      compare with a trace
"""

from __future__ import annotations

import argparse
import re
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sass_static_view import (  # noqa: E402
    RZ,
    MASK64,
    Inst,
    StaticView,
    _finalize,
    build_static_view,
    TRACE_MEM_ACCESS_LOAD,
    TRACE_MEM_ACCESS_STORE,
    TRACE_MEM_ACCESS_EXTENDED,
)

_PC_RE = re.compile(r"^\s*/\*([0-9a-fA-F]{4,})\*/\s+(.*?)\s*;\s*(?:/\*.*)?$")
_FUNC_RE = re.compile(r"^\s*Function\s*:\s*(\S.*?)\s*$")
_GUARD_RE = re.compile(r"^@(!?)(U?P\d|U?PT)\s+(.*)$")
_REG_RE = re.compile(r"^([-~!|]*)R(\d+|Z)\|?((?:\.[A-Za-z0-9_]+)*)$")
_UREG_RE = re.compile(r"^([-~!|]*)UR(\d+|Z)\|?((?:\.[A-Za-z0-9_]+)*)$")
_PRED_RE = re.compile(r"^(!?)(U?)P(\d|T)$")
_HEX_RE = re.compile(r"^(-?)0x([0-9a-fA-F]+)$")
_INT_RE = re.compile(r"^(-?)(\d+)$")
_BREG_RE = re.compile(r"^B(\d+)$")
_CBANK_RE = re.compile(r"^c\[")
_INNER_R = re.compile(r"(?<![A-Za-z0-9_])R(\d+|Z)(?![A-Za-z0-9_])")

# kinds of operands
K_R, K_UR, K_P, K_IMM, K_MREF, K_CBANK, K_B, K_OTHER = ("R", "UR", "P", "IMM", "MREF", "CBANK", "B", "OTHER")

# memory spaces of NVBit
SP_NONE, SP_LOCAL, SP_GENERIC, SP_GLOBAL, SP_SHARED, SP_CONST = 0, 1, 2, 3, 4, 5

_MEM_SPACE = {
    "LDG": SP_GLOBAL,
    "STG": SP_GLOBAL,
    "REDG": SP_GLOBAL,
    "ATOMG": SP_GLOBAL,
    "LDGSTS": SP_GLOBAL,
    "LDL": SP_LOCAL,
    "STL": SP_LOCAL,
    "LDS": SP_SHARED,
    "STS": SP_SHARED,
    "ATOMS": SP_SHARED,
    "REDAS": SP_SHARED,
    "STAS": SP_SHARED,
    "LD": SP_GENERIC,
    "ST": SP_GENERIC,
    "ATOM": SP_GENERIC,
    "RED": SP_GENERIC,
    "LDC": SP_CONST,
    "LDSM": SP_SHARED,
    "STSM": SP_SHARED,
}
_LOADS = frozenset(("LDG", "LDL", "LDS", "LD", "LDC", "LDGSTS", "LDSM"))
_STORES = frozenset(("STG", "STL", "STS", "ST", "REDG", "RED", "REDAS", "STAS", "STSM"))
_ATOMS = frozenset(("ATOMG", "ATOMS", "ATOM"))


class Operand(object):
    __slots__ = ("kind", "num", "imm", "raw", "base")

    def __init__(self, kind, raw):
        self.kind = kind
        self.raw = raw
        self.num = None
        self.imm = None
        self.base = None

    def __repr__(self):
        return "Op(%s %s)" % (self.kind, self.raw)


def _split_ops(text):
    out, cur, depth = [], [], 0
    for ch in text:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if depth == 0 and (ch == "," or ch.isspace()):
            if cur:
                out.append("".join(cur))
                cur = []
            continue
        cur.append(ch)
    if cur:
        out.append("".join(cur))
    return out


def parse_operand(tok):
    m = _REG_RE.match(tok)
    if m:
        o = Operand(K_R, tok)
        o.num = RZ if m.group(2) == "Z" else int(m.group(2))
        return o
    m = _UREG_RE.match(tok)
    if m:
        o = Operand(K_UR, tok)
        o.num = RZ if m.group(2) == "Z" else int(m.group(2))
        return o
    m = _PRED_RE.match(tok)
    if m:
        o = Operand(K_P, tok)
        o.num = 7 if m.group(3) == "T" else int(m.group(3))
        return o
    m = _HEX_RE.match(tok)
    if m:
        o = Operand(K_IMM, tok)
        v = int(m.group(2), 16)
        o.imm = -v if m.group(1) else v
        return o
    m = _INT_RE.match(tok)
    if m:
        o = Operand(K_IMM, tok)
        v = int(m.group(2))
        o.imm = -v if m.group(1) else v
        return o
    if _CBANK_RE.match(tok):
        return Operand(K_CBANK, tok)
    if tok.startswith("gdesc["):
        return Operand(K_OTHER, tok)  # not in the trace
    if "[" in tok:
        o = Operand(K_MREF, tok)
        inner = tok[tok.rfind("[") + 1 : tok.rfind("]")]
        rm = _INNER_R.search(inner)
        o.base = None if rm is None else (RZ if rm.group(1) == "Z" else int(rm.group(1)))
        return o
    m = _BREG_RE.match(tok)
    if m:
        o = Operand(K_B, tok)
        o.num = int(m.group(1))
        return o
    return Operand(K_OTHER, tok)


class SassInst(object):
    """One line of the listing with all operands"""

    __slots__ = ("pc", "text", "guard", "opcode", "base", "ops")

    def __init__(self, pc, text):
        self.pc = pc
        self.text = text
        body = text.strip()
        self.guard = None
        m = _GUARD_RE.match(body)
        if m:
            self.guard = m.group(2)
            body = m.group(3)
        parts = body.split(None, 1)
        self.opcode = parts[0]
        self.base = self.opcode.split(".", 1)[0]
        self.ops = [parse_operand(t) for t in _split_ops(parts[1])] if len(parts) > 1 else []

    def trace_fields(self):
        dsts, srcs = [], []
        imm = 0
        seen_imm = False
        for i, o in enumerate(self.ops):
            if o.kind == K_R:
                if i == 0:
                    dsts.append(o.num)
                else:
                    srcs.append(o.num)
            elif o.kind == K_MREF:
                srcs.append(0 if o.base is None else o.base)
            elif o.kind == K_IMM:
                imm = o.imm & MASK64
                seen_imm = True
        if self.base in ("BRX", "JMX"):
            imm = 0
        if not seen_imm:
            for o in self.ops:
                if o.kind == K_B:
                    imm = int("b%d" % o.num, 16)
        memwidth, space, flags = _mem_fields(self.opcode, self.base)
        return dsts, srcs, imm, memwidth, space, flags

    def to_inst(self):
        dsts, srcs, imm, mw, sp, fl = self.trace_fields()
        return Inst(self.pc, self.opcode, dsts, srcs, imm, mw, sp, fl, 0, 1 if mw > 0 else -1)

    def __repr__(self):
        return "SassInst(0x%04x %s)" % (self.pc, self.text)


def _mem_fields(opcode, base):
    space = _MEM_SPACE.get(base, SP_NONE)
    if space == SP_NONE:
        if base == "SHFL":
            return 0, 0, TRACE_MEM_ACCESS_STORE
        if base == "FENCE":
            return 0, SP_GENERIC, 0
        if base in ("SYNCS", "ARRIVES"):
            toks = opcode.split(".")[1:]
            return (16 if "128" in toks else 8 if "64" in toks else 4), 0, 0
        return 0, 0, 0
    flags = 0
    if base in _LOADS:
        flags |= TRACE_MEM_ACCESS_LOAD
    if base in _STORES:
        flags |= TRACE_MEM_ACCESS_STORE
    if base in _ATOMS:
        flags |= TRACE_MEM_ACCESS_LOAD | TRACE_MEM_ACCESS_STORE
    toks = opcode.split(".")[1:]
    if "E" in toks:
        flags |= TRACE_MEM_ACCESS_EXTENDED
    if base == "LDC":
        return 0, space, flags  # LDC carries no address
    width = 4
    if base in ("LDSM", "STSM"):
        # LDSM.16.M88.4: the first number is the width in bytes
        for t in toks:
            if t.isdigit():
                return int(t), space, flags
    if "128" in toks:
        width = 16
    elif "64" in toks:
        width = 8
    elif "U8" in toks or "S8" in toks:
        width = 1
    elif "U16" in toks or "S16" in toks:
        width = 2
    return width, space, flags


def list_functions(path):
    out = []
    cur = None
    n = 0
    with open(path, errors="replace") as fh:
        for ln in fh:
            m = _FUNC_RE.match(ln)
            if m:
                if cur is not None:
                    out.append((cur, n))
                cur = m.group(1)
                n = 0
                continue
            if cur is not None and _PC_RE.match(ln):
                n += 1
    if cur is not None:
        out.append((cur, n))
    return out


def read_function(path, mangled, exact=True):
    hits = {}
    cur = None
    on = False
    with open(path, errors="replace") as fh:
        for ln in fh:
            m = _FUNC_RE.match(ln)
            if m:
                cur = m.group(1)
                on = (cur == mangled) if exact else (mangled in cur)
                if on:
                    if cur in hits:
                        raise RuntimeError("function %s appears twice in %s" % (cur, path))
                    hits[cur] = []
                continue
            if on:
                pm = _PC_RE.match(ln)
                if pm:
                    hits[cur].append(SassInst(int(pm.group(1), 16), pm.group(2)))
    if not hits:
        return None, None
    if len(hits) > 1:
        raise RuntimeError("ambiguous function match %r in %s: %s" % (mangled, path, sorted(hits)[:4]))
    name = next(iter(hits))
    insts = hits[name]
    pcs = [s.pc for s in insts]
    if pcs != sorted(set(pcs)):
        raise RuntimeError("non-monotonic / duplicate PCs in %s" % name)
    return name, insts


def read_text(path):
    out = []
    with open(path, errors="replace") as fh:
        for ln in fh:
            pm = _PC_RE.match(ln)
            if pm:
                out.append(SassInst(int(pm.group(1), 16), pm.group(2)))
    return out


def view_from_sass(insts, name="", path="<sass>"):
    view = StaticView(path)
    view.header = {"kernel name": name, "accelsim tracer version": "7"}
    for s in insts:
        i = s.to_inst()
        i.n_fire = 1
        view.insts[s.pc] = i
    view.warps = 1
    view.thread_blocks = 1
    view.dyn_insts = len(view.insts)
    _finalize(view)
    return view


def regress(sass_insts, trace_view):
    by_pc = {s.pc: s for s in sass_insts}
    r = dict(traced=len(trace_view.order), missing=0, opcode=0, dsts=0, srcs=0, imm=0, mem=0, exact=0, examples=[])
    for pc in trace_view.order:
        t = trace_view.insts[pc]
        s = by_pc.get(pc)
        if s is None:
            r["missing"] += 1
            if len(r["examples"]) < 12:
                r["examples"].append("0x%x missing-from-sass (%s)" % (pc, t.opcode))
            continue
        d, sr, imm, mw, sp, fl = s.trace_fields()
        bad = []
        if s.opcode != t.opcode and not (s.opcode == "CGAERRBAR" and t.opcode == "ERRBAR"):
            bad.append("opcode")
        if list(d) != list(t.dsts):
            bad.append("dsts")
        if list(sr) != list(t.srcs):
            bad.append("srcs")
        if imm != t.imm:
            bad.append("imm")
        if (mw, sp, fl) != (t.memwidth, t.mem_space, t.mem_access_flags):
            bad.append("mem")
        if not bad:
            r["exact"] += 1
            continue
        for b in bad:
            r[b] += 1
        if len(r["examples"]) < 12:
            r["examples"].append(
                "0x%x %s: %s | sass d=%s s=%s imm=0x%x mem=%s | trace d=%s "
                "s=%s imm=0x%x mem=%s"
                % (
                    pc,
                    ",".join(bad),
                    s.text,
                    d,
                    sr,
                    imm,
                    (mw, sp, fl),
                    t.dsts,
                    t.srcs,
                    t.imm,
                    (t.memwidth, t.mem_space, t.mem_access_flags),
                )
            )
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sass")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--func", help="mangled name (exact) or substring")
    ap.add_argument("--regress", help="trace to compare with (.traceg or .traceg.xz)")
    ap.add_argument("--max-warps", type=int, default=None)
    a = ap.parse_args(argv)
    if a.list:
        for name, n in list_functions(a.sass):
            print("%6d  %s" % (n, name))
        return 0
    if a.regress:
        tv = build_static_view(a.regress, max_warps=a.max_warps)
        name, insts = read_function(a.sass, tv.kernel_name)
        if insts is None:
            print("REGRESS FAIL: %s holds no function %s" % (a.sass, tv.kernel_name))
            return 1
        r = regress(insts, tv)
        ok = r["exact"] == r["traced"]
        print(
            "REGRESS %s: traced=%d exact=%d missing=%d opcode=%d dsts=%d "
            "srcs=%d imm=%d mem=%d (%s)"
            % (
                "PASS" if ok else "FAIL",
                r["traced"],
                r["exact"],
                r["missing"],
                r["opcode"],
                r["dsts"],
                r["srcs"],
                r["imm"],
                r["mem"],
                name[:60],
            )
        )
        for e in r["examples"]:
            print("   " + e)
        return 0 if ok else 1
    if not a.func:
        ap.error("--func, --list or --regress")
    name, insts = read_function(a.sass, a.func, exact=False)
    if insts is None:
        print("no function matches %r" % a.func)
        return 1
    v = view_from_sass(insts, name=name, path=a.sass)
    print("function       : %s" % name)
    print("static insts   : %d" % v.n_insts)
    print("fingerprint    : %016x (ALL SASS PCs -- a trace's fp covers the traced PCs only)" % v.fingerprint)
    print("basic blocks   : %d" % len(v.bb_starts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
