#!/usr/bin/env python3
"""Write a trace of a kernel from its SASS listing, for tests of the converter.

Each warp runs the instructions in the order of their addresses: branches forward are taken if they have no guard,
all other branches are not. --passes N repeats the addresses --loop lo:hi N times, and --skip w:lo:hi leaves addresses
out for warp w. Memory instructions get an empty mask, so there are no addresses.

usage: synth_trace.py --sass M.sass --func <name> --out T.traceg.xz [--tbs 2] [--warps 2] [--kid 1]
                      [--loop 0x11b0:0x4b90 --passes 3] [--skip 1:0x4d70:0x8920]
"""

from __future__ import annotations

import argparse
import lzma
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sass_to_view as sv  # noqa: E402

FORMAT_LINE = (
    "#traces format = [line_num] PC mask dest_num [reg_dests] opcode "
    "src_num [reg_srcs] mem_width [adrrescompress?] [mem_addresses] "
    "immediate mem_space mem_access_flags mem_ref_idx mem_ref_count "
    "store_data_kind store_data_bytes store_data_unique "
    "store_data_zero_bytes store_data_one_bits store_data_xor_bits "
    "store_data_hash"
)


EMPTY_STORE_HASH = "12638161911788193143"


def inst_line(s):
    d, sr, imm, mw, sp, fl = s.trace_fields()
    mask = 0xFFFFFFFF
    tk = ["%04x" % s.pc, None, str(len(d))]
    tk += ["R%d" % r for r in d]
    tk += [s.opcode, str(len(sr))]
    tk += ["R%d" % r for r in sr]
    tk.append(str(mw))
    if mw > 0:
        mask = 0
        tk += ["1", "0x0", "0"]
    if imm >= 1 << 63:
        imm -= 1 << 64
    tk += [str(imm), str(sp), str(fl), "0" if mw > 0 else "-1", "1" if mw > 0 else "0"]
    if mw > 0 and (fl & 2):
        tk += ["1", str(mw), "0", "0", "0", "0", EMPTY_STORE_HASH]
    else:
        tk += ["0"] * 7
    tk[1] = "%08x" % mask
    return " ".join(tk) + " "


def walk(insts):
    by_pc = {s.pc: i for i, s in enumerate(insts)}
    out = []
    i = 0
    while i < len(insts):
        s = insts[i]
        out.append(s)
        if s.guard is None and s.base in ("EXIT", "RET"):
            break
        if s.guard is None and s.base == "BRA":
            tgt = None
            for o in s.ops:
                if o.kind == sv.K_IMM:
                    tgt = o.imm
            if tgt is not None and tgt > s.pc and tgt in by_pc:
                i = by_pc[tgt]
                continue
        i += 1
    return out


def synth(insts, name, out_path, tbs=1, warps=1, loop=None, passes=1, skips=(), kid=1, all_pcs=False):
    path = list(insts) if all_pcs else walk(insts)
    nregs = 1 + max([o.num for s in insts for o in s.ops if o.kind == sv.K_R and o.num != sv.RZ] + [8])
    hdr = [
        "-kernel name = %s" % name,
        "-kernel id = %d" % kid,
        "-grid dim = (%d,1,1)" % tbs,
        "-block dim = (%d,%d,%d)" % (32 * warps, 1, 1),
        "-shmem = 0",
        "-nregs = %d" % nregs,
        "-binary version = 90",
        "-cuda stream id = 0",
        "-shmem base_addr = 0x00007bac00000000",
        "-local mem base_addr = 0x00007bab2d000000",
        "-nvbit version = 1.7.6",
        "-accelsim tracer version = 7",
        "-enable lineinfo = 0",
        "",
        FORMAT_LINE,
        "",
        "",
        "",
    ]
    lines = list(hdr)
    fire = {}
    for tb in range(tbs):
        lines += ["#BEGIN_TB", "", "thread block = %d,0,0" % tb, ""]
        for w in range(warps):
            seq = []
            for s in path:
                if any(sw == w and lo <= s.pc <= hi for sw, lo, hi in skips):
                    continue
                seq.append(s)
            if loop and passes > 1:
                lo, hi = loop
                head = [s for s in seq if s.pc < lo]
                body = [s for s in seq if lo <= s.pc <= hi]
                tail = [s for s in seq if s.pc > hi]
                seq = head + body * passes + tail
            lines += ["warp = %d" % w, "insts = %d" % len(seq)]
            for s in seq:
                lines.append(inst_line(s))
                fire[s.pc] = fire.get(s.pc, 0) + 1
            lines.append("")
        lines += ["#END_TB", ""]
    data = ("\n".join(lines) + "\n").encode("ascii")
    if out_path.endswith(".xz"):
        with lzma.open(out_path, "wb", preset=1) as fh:
            fh.write(data)
    else:
        with open(out_path, "wb") as fh:
            fh.write(data)
    return fire


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sass", required=True)
    ap.add_argument("--func", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tbs", type=int, default=1)
    ap.add_argument("--warps", type=int, default=1)
    ap.add_argument("--loop")
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--skip", action="append", default=[])
    ap.add_argument("--kid", type=int, default=1)
    ap.add_argument("--all-pcs", action="store_true")
    a = ap.parse_args(argv)
    name, insts = sv.read_function(a.sass, a.func, exact=False)
    if insts is None:
        print("no function matches %r" % a.func)
        return 1
    loop = None
    if a.loop:
        lo, hi = a.loop.split(":")
        loop = (int(lo, 16), int(hi, 16))
    skips = []
    for t in a.skip:
        w, lo, hi = t.split(":")
        skips.append((int(w), int(lo, 16), int(hi, 16)))
    fire = synth(insts, name, a.out, a.tbs, a.warps, loop, a.passes, skips, a.kid, all_pcs=a.all_pcs)
    kl = os.path.join(os.path.dirname(os.path.abspath(a.out)), "kernelslist.g")
    with open(kl, "w") as fh:
        fh.write(os.path.basename(a.out) + "\n")
    print("wrote %s: %d distinct PCs, %d dynamic lines; %s" % (a.out, len(fire), sum(fire.values()), kl))
    return 0


if __name__ == "__main__":
    sys.exit(main())
