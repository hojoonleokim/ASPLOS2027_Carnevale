#!/usr/bin/env python3
"""Reference models of the two lanes of the PINI Core and their test vectors.

usage: python3 gen_pini_vectors.py pini <folder>      (writes <folder>/pini/*.hex)
"""

import random
import sys
from pathlib import Path

M64, M63, M32 = (1 << 64) - 1, (1 << 63) - 1, (1 << 32) - 1
AND64, AND32, STEP = 0, 1, 2  # operations of the logic lane
MUL, TRUNC, B2A1 = 0, 1, 2  # operations of the arithmetic lane
CORNERS = [
    0,
    1,
    M64,
    1 << 63,
    M63,
    1 << 62,
    3 << 62,
    (1 << 62) - 1,
    0x5555555555555555,
    0xAAAAAAAAAAAAAAAA,
    0x0F0F0F0F0F0F0F0F,
    0xF0F0F0F0F0F0F0F0,
    0x00FF00FF00FF00FF,
    0xFF00FF00FF00FF00,
    M32,
    M32 << 32,
    0x8080808080808080,
    0x7F7F7F7F7F7F7F7F,
    0x8000800080008000,
    0x7FFF7FFF7FFF7FFF,
    0x8000000080000000,
    0x7FFFFFFF7FFFFFFF,
]


def repeat(value, period, total):
    return sum(value << i for i in range(0, total, period))


def reverse(v, bits):
    """bit reversal within each value of the given width"""
    n = bits.bit_length() - 1
    return sum((v >> (b & -bits | int(f"{b % bits:0{n}b}"[::-1], 2)) & 1) << b for b in range(64))


def fanout(v, bits, rnd):
    """round rnd of the prefix adder: the upper half of each block gets the top bit of the lower half"""
    half = 1 << rnd
    return sum((v >> (b & -2 * half | half - 1) & 1) << b for b in range(bits) if b & half)


def logic_lane(op, phase, imm8, a, b, b_other, r):
    mode, bits, packed, level, out_sel = imm8 & 1, 8 << (imm8 >> 1 & 3), imm8 >> 3 & 1, imm8 >> 4 & 7, imm8 >> 7
    bypass, compress = 0, False
    if op == AND32:
        a, b, b_other, r = a & M32, b & M32, b_other & M32, r & M32
    elif op == STEP and mode == 0:  # one level of the carry tree
        if level == 0:
            total = 64 if packed else bits
            value, sign = repeat((1 << bits - 1) - 1, bits, total), repeat(1 << bits - 1, bits, total)
            a = a & value | (sign if phase == 0 else 0)
            b = b & value | (sign if out_sel and phase == 0 else 0)
            b_other = b_other & value | (sign if out_sel and phase == 1 else 0)
            a, b, b_other = reverse(a, bits), reverse(b, bits), reverse(b_other, bits)
            compress = packed and bits < 64
        shift = bits >> level + 1
        low = (1 << shift) - 1
        if packed:  # the values are half as wide after level 0
            low = repeat(low, bits, 64) if level == 0 else repeat(low, bits // 2, 32)
        bypass = b >> shift & low if out_sel == 0 else 0
        a, b, b_other = a >> shift & low, b & low, b_other & low
        r = r if compress else r & M32
    elif op == STEP:  # one round of the prefix adder
        upper = sum(1 << i for i in range(bits) if i >> level & 1)
        bypass = b if out_sel == 0 else a & ~upper
        a, b, b_other = a & upper, fanout(b, bits, level), fanout(b_other, bits, level)
    s_cross, p_loc = b_other ^ r, a & b ^ ~a & r
    w_cross, p_bypass = a & s_cross, p_loc ^ bypass
    v = p_bypass ^ w_cross
    if compress:
        for shift, mask in ((4, 0x00FF00FF00FF00FF), (8, 0x0000FFFF0000FFFF), (16, M32)):
            if shift >= bits // 2:
                v = (v ^ v >> shift) & mask
    return v


def arith_lane(op, phase, exp_rng, k, a, b, b_other, rw, r):
    if op == MUL:
        return a * (b + r) + a * (b_other - r) + (r if phase == 0 else -r) & M64
    rbit = rw & 1
    if op == TRUNC:
        own, other, value, left = a >> 63, b_other >> 63, (a & M63) >> k, 63 - k
    else:
        own, other, value, left = a & 1, b_other & 1, 0, 0
        if exp_rng:  # the random words are operands
            rbit, r = a >> 1 & 1, b
    z = own ^ other ^ rbit  # opened as (own ^ mask) ^ (other ^ mask')
    if phase == 0:
        share = rbit - r
        return value + ((1 - share if z else share) << left) & M64
    return -value + ((-r if z else r) << left) & M64


def generate(out):
    rng = random.Random(20261321)
    word, half = lambda: rng.getrandbits(64), lambda: rng.getrandbits(32)
    pick = lambda corner, i: CORNERS[i % len(CORNERS)] if corner else word()
    files = {
        name: []
        for name in (
            "stim_pini_logic_lane64",
            "exp_pini_logic_lane64",
            "stim_pini_arith_lane64",
            "exp_pini_arith_lane64",
        )
    }

    def logic(op, imm8, a, b, r):
        """P0 and P1; a, b: both shares. stim {op[4], phase[4], imm8[8], a, b, b_other, r}"""
        for phase in (0, 1):
            args = a[phase], b[phase], b[1 - phase], r
            files["stim_pini_logic_lane64"].append(f"{op:x}{phase:x}{imm8:02x}" + "".join(f"{x:016x}" for x in args))
            files["exp_pini_logic_lane64"].append(f"{logic_lane(op, phase, imm8, *args):016x}")

    def arith(op, a, b, b_other, rw=0, r=0, k=0, exp_rng=0):
        """P0 and P1. stim {op[4], phase | exp_rng << 1, k[8], a, b, b_other, rw[32], r}"""
        for phase in (0, 1):
            args = a[phase], b[phase], b_other[phase]
            files["stim_pini_arith_lane64"].append(
                f"{op:x}{phase | exp_rng << 1:x}{k:02x}" + "".join(f"{x:016x}" for x in args) + f"{rw:08x}{r:016x}"
            )
            files["exp_pini_arith_lane64"].append(f"{arith_lane(op, phase, exp_rng, k, *args, rw, r):016x}")

    for op in (AND64, AND32):
        for i in range(64):
            a0, b0, a1, b1 = pick(i < 22, i), pick(i < 22, 3 * i), word(), word()
            if op == AND32 and i >= 22:  # the lane has to ignore the high halves
                a0, b0, a1, b1 = (
                    a0 | 0xA5A50001 << 32,
                    b0 | 0x5A5A0002 << 32,
                    a1 | 0x3C3C0004 << 32,
                    b1 | 0xC3C30008 << 32,
                )
            logic(op, 0, (a0, a1), (b0, b1), word())
    steps = [(0, packed, w, level) for packed in (0, 1) for w in range(4) for level in range(w + 3)]
    steps += [(1, 0, w, rnd) for w in range(4) for rnd in range(w + 3)]
    for mode, packed, w, level in steps:
        for out_sel in (0, 1):
            for i in range(8):
                p = pick(i < 4, i), word()
                g = pick(i < 4, i + (7 if mode else 5)), word()
                logic(STEP, mode | w << 1 | packed << 3 | level << 4 | out_sel << 7, p, p if out_sel else g, word())

    for i in range(256):
        x0, y0, x1, y1 = pick(i < 22, i), pick(i < 22, 5 * i), word(), word()
        arith(MUL, (x0, x1), (y0, y1), (y1, y0), r=half() << 32 | half())
    for k in range(1, 63):
        for x in [(0, 0), (1 << 63, 1 << 63), (1 << 62, 0), (M64, 1)] + [None] * 4:
            x = x or (word(), word())
            arith(TRUNC, x, (0, 0), x[::-1], rw=half(), r=half() << 32 | half(), k=k)
    for exp_rng in (0, 1):
        for i in range(64):
            x, rw, r = (i & 1, i >> 1 & 1), half(), half() << 32 | half()
            if exp_rng:
                arith(B2A1, [s | (rw & 3) << 1 for s in x], (r, r), x[::-1], exp_rng=1)
            else:
                arith(B2A1, x, (0, 0), x[::-1], rw=rw, r=r)

    out.mkdir(parents=True, exist_ok=True)
    for name, lines in files.items():
        (out / f"{name}.hex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    generate(Path(sys.argv[2]) / sys.argv[1])
