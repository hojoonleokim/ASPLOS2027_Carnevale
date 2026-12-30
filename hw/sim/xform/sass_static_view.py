#!/usr/bin/env python3
"""Static view of a kernel from its Accel-Sim trace: instructions, basic blocks, control flow, and execution counts.

usage: sass_static_view.py <trace.traceg.xz> [--json out.json] [--summary]

The parser reads the same fields as inst_trace_t::parse_from_string of Accel-Sim (versions 5 and 7 of the tracer).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys


RZ = 255

ADDR_LIST_ALL = 0
ADDR_BASE_STRIDE = 1
ADDR_BASE_DELTA = 2

TRACE_MEM_ACCESS_LOAD = 1
TRACE_MEM_ACCESS_STORE = 2
TRACE_MEM_ACCESS_EXTENDED = 4

MASK64 = (1 << 64) - 1

# BSYNC names a barrier register, so its immediate is not the target of a branch
BRANCH_IMM_OPS = frozenset(("BRA", "BRX", "JMP", "JMX", "CALL", "BSSY", "BSYNC"))

TERMINATOR_OPS = frozenset(BRANCH_IMM_OPS | {"RET", "EXIT"})

FNV64_OFFSET = 0xCBF29CE484222325
FNV64_PRIME = 0x100000001B3


def fnv1a64(data: bytes) -> int:
    h = FNV64_OFFSET
    for b in data:
        h ^= b
        h = (h * FNV64_PRIME) & MASK64
    return h


class TraceFormatError(RuntimeError):
    pass


class WarpUnionError(RuntimeError):
    pass


class Inst(object):
    __slots__ = (
        "pc",
        "opcode",
        "base",
        "dsts",
        "srcs",
        "imm",
        "memwidth",
        "mem_space",
        "mem_access_flags",
        "mem_ref_count",
        "n_fire",
        "n_fire_masked0",
        "addr_mode",
    )

    def __init__(self, pc, opcode, dsts, srcs, imm, memwidth, mem_space, mem_access_flags, mem_ref_count, addr_mode):
        self.pc = pc
        self.opcode = opcode
        self.base = opcode.split(".", 1)[0]
        self.dsts = dsts
        self.srcs = srcs
        self.imm = imm
        self.memwidth = memwidth
        self.mem_space = mem_space
        self.mem_access_flags = mem_access_flags
        self.mem_ref_count = mem_ref_count
        self.addr_mode = addr_mode
        self.n_fire = 0
        self.n_fire_masked0 = 0

    @property
    def ndst(self):
        return len(self.dsts)

    @property
    def nsrc(self):
        return len(self.srcs)

    @property
    def is_wide(self):
        return self.base in ("IMAD", "UIMAD") and ".WIDE" in self.opcode

    def def_regs(self):
        out = []
        for d in self.dsts:
            if d == RZ:
                continue
            out.append(d)
            if self.is_wide:
                out.append(d + 1)
            elif self.memwidth > 4 and len(self.dsts) == 1 and (self.mem_access_flags & TRACE_MEM_ACCESS_LOAD):
                # LDG.E.64 R6 writes R6 and R7, .128 writes R6 to R9
                for k in range(1, (self.memwidth + 3) // 4):
                    out.append(d + k)
        return out

    def identity(self):
        return (
            self.opcode,
            len(self.dsts),
            tuple(self.dsts),
            len(self.srcs),
            tuple(self.srcs),
            self.imm,
            self.memwidth,
        )

    def to_dict(self):
        return {
            "pc": self.pc,
            "opcode": self.opcode,
            "dsts": list(self.dsts),
            "srcs": list(self.srcs),
            "imm": self.imm,
            "memwidth": self.memwidth,
            "mem_space": self.mem_space,
            "mem_access_flags": self.mem_access_flags,
            "n_fire": self.n_fire,
            "n_fire_masked0": self.n_fire_masked0,
        }

    def __repr__(self):
        return "Inst(0x%x %s dsts=%s srcs=%s imm=0x%x)" % (self.pc, self.opcode, self.dsts, self.srcs, self.imm)


def parse_inst_line(text, trace_version, enable_lineinfo):
    tk = text.split()
    i = 0
    n = len(tk)

    def need(k):
        if i + k > n:
            raise TraceFormatError("truncated trace line: %r" % text)

    if trace_version < 3:
        need(4)
        i += 4  # thread block and warp
    if enable_lineinfo:
        need(1)
        i += 1  # line number

    need(2)
    pc = int(tk[i], 16)
    i += 1
    mask = int(tk[i], 16)
    i += 1

    need(1)
    ndst = int(tk[i])
    i += 1
    dsts = []
    need(ndst)
    for _ in range(ndst):
        dsts.append(_reg(tk[i]))
        i += 1

    need(1)
    opcode = tk[i]
    i += 1

    need(1)
    nsrc = int(tk[i])
    i += 1
    srcs = []
    need(nsrc)
    for _ in range(nsrc):
        srcs.append(_reg(tk[i]))
        i += 1

    need(1)
    memwidth = int(tk[i])
    i += 1

    addr_mode = -1
    if memwidth > 0:
        need(1)
        addr_mode = int(tk[i])
        i += 1
        active = bin(mask).count("1")
        if addr_mode == ADDR_LIST_ALL:
            need(active)
            i += active
        elif addr_mode == ADDR_BASE_STRIDE:
            need(2)
            i += 2  # first address and stride
        elif addr_mode == ADDR_BASE_DELTA:
            deltas = active
            if trace_version >= 6 and deltas > 0:
                deltas -= 1
            need(1 + deltas)
            i += 1 + deltas  # first address and differences
        elif trace_version >= 6:
            raise TraceFormatError("unknown address mode %d at pc 0x%x" % (addr_mode, pc))

    mem_space = 0
    mem_access_flags = 0
    mem_ref_count = 0
    if trace_version >= 6:
        need(5)
        imm = int(tk[i]) & MASK64
        i += 1
        mem_space = int(tk[i])
        i += 1
        mem_access_flags = int(tk[i])
        i += 1
        i += 1
        mem_ref_count = int(tk[i])
        i += 1
    else:
        need(1)
        imm = int(tk[i]) & MASK64
        i += 1

    if trace_version >= 7:
        need(7)
        i += 7

    if i != n:
        raise TraceFormatError("trailing tokens (%d parsed of %d) at pc 0x%x: %r" % (i, n, pc, text))

    return pc, mask, Inst(pc, opcode, dsts, srcs, imm, memwidth, mem_space, mem_access_flags, mem_ref_count, addr_mode)


def _reg(tok):
    if tok[:1] in ("R", "r"):
        try:
            return int(tok[1:])
        except ValueError:
            pass
    raise TraceFormatError("unparsable register operand %r" % tok)


class StaticView(object):
    def __init__(self, path):
        self.path = path
        self.header = {}
        self.insts = {}
        self.order = []
        self.warps = 0
        self.thread_blocks = 0
        self.dyn_insts = 0
        self.transitions = set()
        self.unpredicted = []
        self.cfg_augmented = False
        self.bb_of = {}
        self.bb_starts = []
        self.back_edges = []
        self.call_sites = {}
        self.callee_bodies = {}
        self.implicit_call_sites = {}
        self.ret_returns = {}
        self.fingerprint = 0

    @property
    def kernel_name(self):
        return self.header.get("kernel name", "")

    @property
    def kernel_id(self):
        return int(self.header.get("kernel id", -1))

    @property
    def nregs(self):
        return int(self.header.get("nregs", 0))

    @property
    def shmem(self):
        return int(self.header.get("shmem", 0))

    @property
    def trace_version(self):
        return int(self.header.get("accelsim tracer version", 7))

    @property
    def grid(self):
        return self.header.get("grid dim", (0, 0, 0))

    @property
    def block(self):
        return self.header.get("block dim", (0, 0, 0))

    @property
    def n_insts(self):
        return len(self.order)

    def to_dict(self, with_insts=True):
        d = {
            "path": self.path,
            "kernel_name": self.kernel_name,
            "kernel_id": self.kernel_id,
            "grid": list(self.grid),
            "block": list(self.block),
            "shmem": self.shmem,
            "nregs": self.nregs,
            "trace_version": self.trace_version,
            "binary_version": self.header.get("binary version"),
            "enable_lineinfo": self.header.get("enable lineinfo", 0),
            "fingerprint": "%016x" % self.fingerprint,
            "insts": self.n_insts,
            "warps": self.warps,
            "thread_blocks": self.thread_blocks,
            "dyn_insts": self.dyn_insts,
            "basic_blocks": len(self.bb_starts),
            "back_edges": len(self.back_edges),
            "cfg_augmented": self.cfg_augmented,
            "unpredicted_transitions": [["0x%x" % p, "0x%x" % q] for p, q in self.unpredicted],
            "call_sites": {"0x%x" % k: "0x%x" % v for k, v in sorted(self.call_sites.items())},
            "implicit_call_sites": {
                "0x%x" % k: ["0x%x" % p for p in sorted(v)] for k, v in sorted(self.implicit_call_sites.items())
            },
            "ret_returns": {"0x%x" % k: ["0x%x" % p for p in sorted(v)] for k, v in sorted(self.ret_returns.items())},
            "callee_bodies": {"0x%x" % k: ["0x%x" % p for p in v] for k, v in sorted(self.callee_bodies.items())},
        }
        if with_insts:
            d["inst_map"] = [self.insts[p].to_dict() for p in self.order]
        return d


def _open_stream(path):
    if path.endswith(".xz"):
        return subprocess.Popen(["xz", "-dc", path], stdout=subprocess.PIPE, bufsize=1 << 22)
    if path.endswith(".gz"):
        return subprocess.Popen(["gzip", "-dc", path], stdout=subprocess.PIPE, bufsize=1 << 22)
    return subprocess.Popen(["cat", path], stdout=subprocess.PIPE, bufsize=1 << 22)


def _iter_lines(path):
    proc = _open_stream(path)
    fh = proc.stdout
    tail = b""
    read = fh.read
    try:
        while True:
            chunk = read(1 << 22)
            if not chunk:
                break
            data = tail + chunk
            cut = data.rfind(b"\n")
            if cut < 0:
                tail = data
                continue
            tail = data[cut + 1 :]
            for line in data[:cut].split(b"\n"):
                yield line
        if tail:
            yield tail
    finally:
        try:
            fh.close()
        except Exception:
            pass
        proc.wait()
    if proc.returncode:
        raise TraceFormatError("decompressor exited %d for %s" % (proc.returncode, path))


_HEXSET = frozenset(b"0123456789abcdefABCDEF")


def _parse_header_line(view, line):
    txt = line.decode("utf-8", "replace").strip()
    if not txt.startswith("-"):
        return
    key, _, val = txt[1:].partition("=")
    key = key.strip()
    val = val.strip()
    if key in ("grid dim", "block dim"):
        val = tuple(int(x) for x in val.strip("()").split(","))
    view.header[key] = val


def build_static_view(path, max_warps=None, progress=None):
    view = StaticView(path)
    insts = view.insts
    trans = view.transitions
    sfx = {}
    memstrict = {}

    in_body = False
    tv = 7
    lineinfo = 0
    prev_pc = None
    warps = 0
    tbs = 0
    dyn = 0
    call_stack = []
    callee_bodies = view.callee_bodies
    call_sites = view.call_sites
    pending_call = None

    for line in _iter_lines(path):
        if not line:
            continue
        c = line[0]
        if c in _HEXSET and in_body:
            # an instruction
            sp0 = line.find(b" ") + 1 if lineinfo else 0  # behind the line number
            sp = line.find(b" ", sp0)
            sp2 = line.find(b" ", sp + 1)
            pc = int(line[sp0:sp], 16)
            mask = int(line[sp + 1 : sp2], 16)
            inst = insts.get(pc)
            if inst is None:
                pc2, _mask, inst = parse_inst_line(line.decode("ascii", "replace").strip(), tv, lineinfo)
                if pc2 != pc:
                    raise TraceFormatError("pc mismatch %x/%x" % (pc, pc2))
                insts[pc] = inst
                if inst.memwidth == 0:
                    # the fields behind the mask are the same for all warps
                    sfx[pc] = line[sp2:]
                else:
                    # the addresses differ between warps, the text before them does not
                    k = inst.ndst + inst.nsrc + 5
                    off = sp2
                    for _ in range(k):
                        off = line.find(b" ", off + 1)
                        if off < 0:
                            off = len(line)
                            break
                    sfx[pc] = line[sp2:off]
                    memstrict[pc] = 0
            else:
                exp = sfx[pc]
                if line[sp2 : sp2 + len(exp)] != exp:
                    _union_check(inst, line, tv, lineinfo, pc)
                elif pc in memstrict:
                    nseen = memstrict[pc]
                    if nseen < _STRICT_MEM_OCCURRENCES:
                        memstrict[pc] = nseen + 1
                        _union_check(inst, line, tv, lineinfo, pc)
            inst.n_fire += 1
            if mask == 0:
                inst.n_fire_masked0 += 1
            dyn += 1
            if prev_pc is not None:
                trans.add((prev_pc, pc))
            if pending_call is not None:
                callee_bodies.setdefault(pending_call, set())
                call_stack.append(pending_call)
                pending_call = None
            if call_stack:
                callee_bodies[call_stack[-1]].add(pc)
            base = inst.base
            if base == "CALL":
                call_sites[pc] = inst.imm
                if mask != 0:
                    pending_call = pc
            elif base == "RET" and call_stack and mask != 0:
                call_stack.pop()
            prev_pc = pc
            continue

        # a marker or the header
        if c == 45:
            _parse_header_line(view, line)
            continue
        txt = line.decode("utf-8", "replace").strip()
        if not txt:
            continue
        if txt.startswith("#traces format"):
            in_body = True
            tv = int(view.header.get("accelsim tracer version", 7))
            lineinfo = int(view.header.get("enable lineinfo", 0) or 0)
            continue
        if txt == "#BEGIN_TB":
            in_body = True
            tbs += 1
            continue
        if txt == "#END_TB":
            prev_pc = None
            continue
        if txt.startswith("thread block"):
            prev_pc = None
            continue
        if txt.startswith("warp = "):
            warps += 1
            prev_pc = None
            call_stack = []
            pending_call = None
            if max_warps is not None and warps > max_warps:
                break
            if progress and warps % progress == 0:
                sys.stderr.write("  ... warp %d, %d dyn insts, %d pcs\n" % (warps, dyn, len(insts)))
                sys.stderr.flush()
            continue
        if txt.startswith("insts = "):
            continue

    view.warps = min(warps, max_warps) if max_warps is not None else warps
    view.thread_blocks = tbs
    view.dyn_insts = dyn
    view.callee_bodies = {k: sorted(v) for k, v in callee_bodies.items()}

    _finalize(view)
    return view


# The addresses of a memory instruction differ between warps: the text before them is compared each time, all fields
# only the first few times.
_STRICT_MEM_OCCURRENCES = 64


def _union_check(inst, line, tv, lineinfo, pc):
    _pc, _mask, other = parse_inst_line(line.decode("ascii", "replace").strip(), tv, lineinfo)
    if other.identity() != inst.identity():
        raise WarpUnionError(
            "warp-union disagreement at pc 0x%x: first=%r later=%r" % (pc, inst.identity(), other.identity())
        )


def _finalize(view):
    view.order = sorted(view.insts)
    view._idx = {pc: i for i, pc in enumerate(view.order)}

    # fingerprint: FNV-1a over addresses and opcodes
    buf = []
    for pc in view.order:
        buf.append("%04x:%s\n" % (pc, view.insts[pc].opcode))
    view.fingerprint = fnv1a64("".join(buf).encode("utf-8"))

    # successors from the instructions
    pred = {}
    for i, pc in enumerate(view.order):
        inst = view.insts[pc]
        succ = set()
        nxt = view.order[i + 1] if i + 1 < len(view.order) else None
        if nxt is not None:
            succ.add(nxt)
        if inst.base in BRANCH_IMM_OPS:
            if inst.base != "BSYNC":
                tgt = inst.imm & 0xFFFFFFFF
                if tgt in view.insts:
                    succ.add(tgt)
        pred[pc] = succ

    # successors from the trace
    for p, q in sorted(view.transitions):
        if q not in pred.get(p, ()):
            view.unpredicted.append((p, q))
            pred.setdefault(p, set()).add(q)
    view.cfg_augmented = bool(view.unpredicted)
    view.back_edges = sorted((p, q) for (p, q) in view.transitions if q <= p)

    # basic blocks
    leaders = set()
    if view.order:
        leaders.add(view.order[0])
    for i, pc in enumerate(view.order):
        inst = view.insts[pc]
        nxt = view.order[i + 1] if i + 1 < len(view.order) else None
        if inst.base in TERMINATOR_OPS and nxt is not None:
            leaders.add(nxt)
        for t in pred[pc]:
            if t != nxt:
                leaders.add(t)
    view.bb_starts = sorted(leaders)
    bb_of = {}
    cur = -1
    starts = set(view.bb_starts)
    for pc in view.order:
        if pc in starts:
            cur += 1
        bb_of[pc] = cur
    view.bb_of = bb_of

    # A call can also be a jump through a register: take the entries and the returns from the trace.
    for p_, q_ in sorted(view.transitions):
        base = view.insts[p_].base
        if base.startswith("RET"):
            view.ret_returns.setdefault(p_, []).append(q_)
            continue
        if base in BRANCH_IMM_OPS:
            continue
        i = view._idx[p_]
        nxt = view.order[i + 1] if i + 1 < len(view.order) else None
        if q_ != nxt:
            view.implicit_call_sites.setdefault(q_, []).append(p_)


def _summary(view):
    out = []
    out.append("trace          : %s" % view.path)
    out.append("kernel name    : %s" % view.kernel_name)
    out.append("kernel id      : %d" % view.kernel_id)
    out.append("grid / block   : %s / %s" % (view.grid, view.block))
    out.append("nregs / shmem  : %d / %d" % (view.nregs, view.shmem))
    out.append("tracer version : v%d (lineinfo=%s)" % (view.trace_version, view.header.get("enable lineinfo")))
    out.append("static insts   : %d distinct PCs" % view.n_insts)
    out.append("fingerprint    : %016x" % view.fingerprint)
    out.append("warps / TBs    : %d / %d" % (view.warps, view.thread_blocks))
    out.append("dynamic insts  : %d" % view.dyn_insts)
    out.append("basic blocks   : %d" % len(view.bb_starts))
    out.append("back edges     : %d" % len(view.back_edges))
    out.append("cfg augmented  : %s (%d unpredicted transitions)" % (view.cfg_augmented, len(view.unpredicted)))
    out.append(
        "call sites     : %d (CALL) + %d implicit entries" % (len(view.call_sites), len(view.implicit_call_sites))
    )
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("trace")
    ap.add_argument("--json", dest="json_out")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--max-warps", type=int, default=None)
    ap.add_argument("--no-inst-map", action="store_true")
    ap.add_argument("--progress", type=int, default=0)
    args = ap.parse_args(argv)

    view = build_static_view(args.trace, max_warps=args.max_warps, progress=args.progress or None)
    if args.summary or not args.json_out:
        print(_summary(view))
    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump(view.to_dict(with_insts=not args.no_inst_map), fh, indent=1, sort_keys=True)
        print("wrote %s" % args.json_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
