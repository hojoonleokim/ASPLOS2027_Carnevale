#!/usr/bin/env python3
"""Tests of the trace converter (Python 3 only)."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import detect_hwfifo as dh  # noqa: E402
import detect_hwlower as dhl  # noqa: E402
import sass_to_view as sv  # noqa: E402
import synth_trace  # noqa: E402
import xspec  # noqa: E402
from sass_static_view import build_static_view  # noqa: E402

FAILS = []


def chk(cond, msg):
    print(f"  {'ok  ' if cond else 'FAIL'} {msg}")
    if not cond:
        FAILS.append(msg)


def _synth_from_lines(td, name, sass_lines, warps=2):
    sass_path = os.path.join(td, name + ".sass")
    trace_path = os.path.join(td, name + ".traceg")
    with open(sass_path, "w") as fh:
        fh.write("\tFunction : %s\n" % name)
        for pc, text in sass_lines:
            fh.write("\t/*%04x*/  %s ;\n" % (pc, text))
    insts = sv.read_text(sass_path)
    synth_trace.synth(insts, name, trace_path, tbs=1, warps=warps, kid=7, all_pcs=True)
    return sass_path, trace_path, build_static_view(trace_path)


def test_random_words():
    print("[1. Random words become 128-bit draws]")
    sass_lines = [
        (0x0010, "IMAD R10, R2, 0x6b8e421a, R2"),
        (0x0020, "IMAD R10, R10, 0x6b8e421a, R10"),
        (0x0030, "IMAD R12, R10, 0x6b8e421a, R10"),
        (0x0040, "IMAD R13, R12, 0x6b8e421a, R12"),
        (0x0050, "IMAD R14, R13, 0x6b8e421a, R13"),
        (0x0060, "@P0 IMAD R15, R14, 0x6b8e421a, R14"),
        (0x0070, "@P0 IMAD R16, R15, 0x6b8e421a, R15"),
        (0x0080, "IMAD.MOV.U32 R17, RZ, RZ, 0x6b8e421a"),
        (0x0090, "IMAD.WIDE.U32 R18, R10, 0x6b8e421a, R10"),
        (0x00A0, "IMAD R20, R10, 0x6b8e421a, R11"),
        (0x00B0, "IMAD R21, R10, 0x12345678, R10"),
        (0x00C0, "EXIT"),
    ]
    with tempfile.TemporaryDirectory() as td:
        sa, tr, view = _synth_from_lines(td, "k_hwf_pack", sass_lines, warps=2)
        res = dh.detect(view, sass_path=sa)
        rules = dh.build_rules(view, res)
        spec = xspec.XSpec(xspec.kernel_line(view, "synth", "ptxas", kid=7), rules)
        chk(xspec.validate(spec, view=view) is True, "the rules are valid")
        chk(
            res["sentinels"] == [0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70],
            "7 marks found, 4 similar instructions left out",
        )
        chk(len(res["blocks"]) == 3, "3 draws: 4 words, 1 word, and 2 words with a guard")
        chk(
            res["total_32b_words_dyn"] == 14 and res["exact_fifo_128b_blocks"] == 4,
            "14 words of 32 bits fill 4 blocks of 128 bits",
        )
        chk(res["charged_128b_ops_dyn"] == 6 and res["conservative_ok"], "6 draws of up to 128 bits are counted")
        p1 = [r for r in rules if r.label == "hwf000_p1"][0]
        chk(p1.get("dsts") == "R10", "a result register is listed once")


def test_all_instructions():
    print("[2. All instructions in one kernel]")
    synth_sass = """
\tFunction : kernel_with_all_instructions
\t/*0010*/ IMAD R10, R2, 0x6b8e421a, R2 ;
\t/*0020*/ IMAD R11, R10, 0x6b8e421a, R10 ;
\t/*0030*/ IMAD R12, R11, 0x6b8e421a, R11 ;
\t/*0040*/ IMAD R13, R12, 0x6b8e421a, R12 ;
\t/*0050*/ IMAD R20, R4, 0x5d4b82e5, R10 ;
\t/*0060*/ IMAD R21, R20, 0x5d4b82e7, R5 ;
\t/*0070*/ IMAD R22, R6, 0x5d4b82e6, R7 ;
\t/*0080*/ IMAD R24, R21, 0x5c3a71d3, R11 ;
\t/*0090*/ IMAD R25, R24, 0x5c3a71d5, R22 ;
\t/*00a0*/ IMAD R26, R21, 0x5c3a71d4, R22 ;
\t/*00b0*/ IMAD R28, R25, 0x5e5c93f7, R12 ;
\t/*00c0*/ IMAD R29, R28, 0x5e5c93f9, R26 ;
\t/*00d0*/ IMAD R30, R25, 0x5e5c93f8, R26 ;
\t/*00e0*/ IMAD R32, R29, 0x5f6da419, R13 ;
\t/*00f0*/ IMAD R33, R32, 0x5f6da41b, R30 ;
\t/*0100*/ IMAD R34, R32, 0x5f6da41a, R30 ;
\t/*0110*/ IMAD R36, R33, 0x607eb52b, R10 ;
\t/*0120*/ IMAD R37, R36, 0x607eb52d, R34 ;
\t/*0130*/ IMAD R38, R36, 0x607eb52c, R34 ;
\t/*0140*/ EXIT ;
"""
    synth_li = (
        '.section .text.kernel_with_all_instructions,"ax",@progbits\n'
        '//## File "mask_stream.cuh", line 10\n'
        "/*0010*/ IMAD R10, R2, 0x6b8e421a, R2 ;\n"
        "/*0020*/ IMAD R11, R10, 0x6b8e421a, R10 ;\n"
        "/*0030*/ IMAD R12, R11, 0x6b8e421a, R11 ;\n"
        "/*0040*/ IMAD R13, R12, 0x6b8e421a, R12 ;\n"
        '//## File "pini_binary.cuh", line 20\n'
        "/*0050*/ IMAD R20, R4, 0x5d4b82e5, R10 ;\n"
        "/*0060*/ IMAD R21, R20, 0x5d4b82e7, R5 ;\n"
        "/*0070*/ IMAD R22, R6, 0x5d4b82e6, R7 ;\n"
        "/*0080*/ IMAD R24, R21, 0x5c3a71d3, R11 ;\n"
        "/*0090*/ IMAD R25, R24, 0x5c3a71d5, R22 ;\n"
        "/*00a0*/ IMAD R26, R21, 0x5c3a71d4, R22 ;\n"
        '//## File "pini_core.cuh", line 30\n'
        "/*00b0*/ IMAD R28, R25, 0x5e5c93f7, R12 ;\n"
        "/*00c0*/ IMAD R29, R28, 0x5e5c93f9, R26 ;\n"
        "/*00d0*/ IMAD R30, R25, 0x5e5c93f8, R26 ;\n"
        '//## File "trunc_ts.cuh", line 40\n'
        "/*00e0*/ IMAD R32, R29, 0x5f6da419, R13 ;\n"
        "/*00f0*/ IMAD R33, R32, 0x5f6da41b, R30 ;\n"
        "/*0100*/ IMAD R34, R32, 0x5f6da41a, R30 ;\n"
        '//## File "pini_core.cuh", line 50\n'
        "/*0110*/ IMAD R36, R33, 0x607eb52b, R10 ;\n"
        "/*0120*/ IMAD R37, R36, 0x607eb52d, R34 ;\n"
        "/*0130*/ IMAD R38, R36, 0x607eb52c, R34 ;\n"
    )
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        sass_p = td / "synth.sass"
        li_p = td / "synth.lineinfo.sass"
        trace_p = td / "kernel-12.traceg"
        spec_p = td / "12_custom.xspec"
        sass_p.write_text(synth_sass)
        li_p.write_text(synth_li)
        insts = sv.read_text(str(sass_p))
        synth_trace.synth(insts, "kernel_with_all_instructions", str(trace_p), tbs=1, warps=2, kid=12, all_pcs=True)
        rep = dhl.write_hwlower_spec(
            str(spec_p),
            str(trace_p),
            kid=12,
            module="selftest",
            sass_path=str(sass_p),
            lineinfo_path=str(li_p),
        )
        chk(
            rep["status"] == "OK" and not rep["unpaired_sentinels"],
            "every mark belongs to an instruction",
        )
        chk(
            rep["static_by_kind"]
            == {
                "HW_PRNG_PULL": 4,
                "HW_MASKSTEP": 1,
                "HW_MASKAND": 1,
                "HW_MASKMUL": 1,
                "HW_MASKTRUNC": 1,
                "HW_B2A1": 1,
            },
            "counts: " + ", ".join(f"{k[3:]} {n}" for k, n in rep["static_by_kind"].items()),
        )
        sp_obj = xspec.parse(spec_p.read_text())
        view = build_static_view(str(trace_p))
        xspec.validate(sp_obj, view)
        fuse_rules = [r for r in sp_obj.rules if r.kind == "fuse64"]
        chk(
            len(fuse_rules) == 5 and all(len(r.get("dsts").split(",")) == 2 for r in fuse_rules),
            "5 rules with two result registers",
        )
        li_prov = rep["lineinfo_provenance"]
        chk(
            li_prov["checked"] is True and li_prov["all_ok"] is True and li_prov["in_allowed_headers"] == 19,
            "all 19 marks come from our headers",
        )
        multi_li = (
            '.section .text.kernel_a,"ax",@progbits\n'
            '//## File "rogue_caller.cu", line 10\n'
            "/*0100*/ IMAD R2, R1, 0x5e5c93f7, R3 ;\n"
            '.section .text.kernel_b,"ax",@progbits\n'
            '//## File "pini_core.cuh", line 20\n'
            "/*0100*/ IMAD R2, R1, 0x5e5c93f7, R3 ;\n"
        )
        r_ma = dhl.verify_lineinfo_provenance([0x100], multi_li, kernel_name="kernel_a")
        r_mb = dhl.verify_lineinfo_provenance([0x100], multi_li, kernel_name="kernel_b")
        r_m_none = dhl.verify_lineinfo_provenance([0x100], multi_li, kernel_name=None)
        chk(
            (r_ma["all_ok"] is False) and (r_mb["all_ok"] is True) and (r_m_none["all_ok"] is False),
            "a mark from another file is found",
        )


def test_block_border():
    print("[3. Instructions across the border of a basic block]")
    pull = ["IMAD R10, R2, 0x6b8e421a, R2", "IMAD R11, R10, 0x6b8e421a, R10"]
    tail = ["MOV R30, R26", "EXIT"]
    step = pull + [
        "IMAD R24, R4, 0x5c3a71d3, R10",
        "IMAD R26, R24, 0x5c3a71d4, R5",
        "BSSY.RECONVERGENT B0, 0x80",
        "IMAD R25, R24, 0x5c3a71d5, R6",
    ]
    lo, hi = pull + ["IMAD R24, R4, 0x5e5c93f7, R10"], "IMAD R26, R24, 0x5e5c93f8, R5"
    for what, body, dsts in (
        ("MaskStep: intermediate value and low word, border, high word", step + tail, "R25,R26"),
        ("MaskMul: intermediate value, border, low word", lo + ["BSSY.RECONVERGENT B0, 0x70", hi] + tail, "R26"),
        (
            "MaskMul: intermediate value, border, its register is written, low word",
            lo + ["BSSY.RECONVERGENT B0, 0x80", "MOV R24, R7", hi] + tail,
            None,
        ),
    ):
        sass = "\n\tFunction : selftest_split\n" + "".join(
            f"\t/*{16 * (i + 1):04x}*/ {l} ;\n" for i, l in enumerate(body)
        )
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            (td / "a.sass").write_text(sass)
            synth_trace.synth(
                sv.read_text(str(td / "a.sass")),
                "selftest_split",
                str(td / "kernel-1.traceg"),
                tbs=1,
                warps=2,
                kid=1,
                all_pcs=True,
            )
            rep = dhl.write_hwlower_spec(
                str(td / "1.xspec"),
                str(td / "kernel-1.traceg"),
                kid=1,
                module="selftest",
                sass_path=str(td / "a.sass"),
            )
            ok = rep["status"] == "OK"
            rules = [r for r in xspec.parse((td / "1.xspec").read_text()).rules if r.kind == "fuse64"] if ok else []
            if dsts:
                chk(ok and [r.get("dsts") for r in rules] == [dsts], f"{what}: one instruction with result {dsts}")
            else:
                chk(not ok, f"{what}: the kernel is refused")


def test_different_instructions():
    print("[4. Marks of different instructions are not joined]")
    # both in one basic block
    sass_same_bb = """
Function : test_cross_stage_same_bb
/*0000*/ IMAD R5, R2, 0x5c3a71d3, R3 ;
/*0010*/ IADD3 R5, R4, R6, RZ ;
/*0020*/ IMAD R7, R5, 0x5c3a71d5, R8 ;
/*0030*/ EXIT ;
"""
    # in two basic blocks
    sass_cross_bb = """
Function : test_cross_stage_cross_bb
/*0000*/ IMAD R5, R2, 0x5c3a71d3, R3 ;
/*0010*/ @P0 BRA 0x0020 ;
/*0020*/ IMAD R7, R5, 0x5c3a71d5, R8 ;
/*0030*/ EXIT ;
"""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for label, txt in (("in one basic block", sass_same_bb), ("in two basic blocks", sass_cross_bb)):
            sp = td / "test.sass"
            sp.write_text(txt)
            insts = sv.read_text(str(sp))
            view = sv.view_from_sass(insts, name="test", path=str(sp))
            res = dhl.detect(view, sass_path=str(sp), check_lineinfo=False)
            unp_mix = [u for u in res["unpaired_sentinels"] if u["kind"] == "HW_MASKSTEP" and u["slot"] == "MIX"]
            merged = [h for h in res["gadgets"] if h.get("lo_pc") is not None and h.get("mix_pc") is not None]
            chk(
                len(unp_mix) == 1 and len(merged) == 0,
                label,
            )


def main():
    tests = (test_random_words, test_all_instructions, test_block_border, test_different_instructions)
    for t in tests:
        t()
    print(f"FAILED ({len(FAILS)} checks)" if FAILS else f"ALL PASS ({len(tests)}/{len(tests)} tests)")
    return bool(FAILS)


if __name__ == "__main__":
    sys.exit(main())
