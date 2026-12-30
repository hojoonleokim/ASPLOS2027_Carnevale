#!/usr/bin/env python3
"""Test vectors of the LATC lane and the CSPRNG units.

usage: python3 gen_carnevale_vectors.py <config> <folder>      (writes <folder>/<config>/*.memh and params.svh)
"""

import itertools
import random
import sys
import zlib
from pathlib import Path

import aes_ref as A
import carnevale_golden as G

AESAVS = Path(__file__).resolve().parent / "vectors/cavp/aesavs"
OUT = Path(sys.argv[2])
M, M32 = G.M, (1 << 32) - 1
KAT = [  # key, block, ciphertext
    (
        0x000102030405060708090A0B0C0D0E0F,
        0x00112233445566778899AABBCCDDEEFF,
        0x69C4E0D86A7B0430D8CDB78070B4C55A,
    ),  # FIPS-197 C.1
    (
        0x2B7E151628AED2A6ABF7158809CF4F3C,
        0x3243F6A8885A308D313198A2E0370734,
        0x3925841D02DC09FBDC118597196A0B32,
    ),  # FIPS-197 B
    (
        0x2B7E151628AED2A6ABF7158809CF4F3C,
        0xF0F1F2F3F4F5F6F7F8F9FAFBFCFDFEFF,
        0xEC8CDF7398607CB0F2D21675EA9EA1E4,
    ),  # SP 800-38A F.5.1
]


def pack(*fields):
    """(value, bits), ... with the most significant field first"""
    v = 0
    for value, bits in fields:
        v = v << bits | value & ((1 << bits) - 1)
    return v


def write_memh(cfg, name, words, bits):
    (OUT / cfg).mkdir(parents=True, exist_ok=True)
    (OUT / cfg / name).write_text("".join(f"{w:0{(bits + 3) // 4}x}\n" for w in words))


def write_params(cfg, **params):
    (OUT / cfg).mkdir(parents=True, exist_ok=True)
    (OUT / cfg / "params.svh").write_text("".join(f"localparam int {k} = {v};\n" for k, v in params.items()))


def gen_latc(cfg):
    """req {en, chk, second, w[3], f[32], c[32]} per cycle, exp d[32] for every record with chk = 1"""
    rng = random.Random(0x1A7C)
    word = lambda: rng.getrandbits(32)
    edge_f = [0, 1, M32, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFFE, 64 * 255 * 255, -64 * 128 * 255 & M32]
    edge_c = [0, 1, M, M - 1, 1 << 63, (1 << 63) - 1, M32 << 32, M32]
    outputs = []  # first half of F, second half of F, w, C; None: a cycle of 32-bit accumulation
    for w, f, c in itertools.product(range(8), edge_f, edge_c):
        half = rng.choice([0, f, word()])
        outputs.append((half, (f - half) & M32, w, c))
    while len(outputs) < 1000:  # MMAs of 1 to 6 outputs
        w = rng.randrange(8)
        outputs += [(word(), word(), w, rng.getrandbits(64)) for _ in range(rng.randrange(1, 7))]
    outputs += [None] * 40 + outputs[-100:]

    req, exp = [], []
    pending = None  # c and d of the next cycle with second = 0

    def cycle(second, f, w, c, d):
        while rng.random() < 0.15:  # en = 0, the other inputs random
            req.append(rng.getrandbits(69))
        req.append(pack((1, 1), (d is not None, 1), (second, 1), (w, 3), (f, 32), (c, 32)))
        if d is not None:
            exp.append(d)

    def first_cycle(f, w):
        nonlocal pending
        cycle(0, f, w, *(pending or (word(), None)))
        c = word()
        pending = c, (c + f) & M32

    for out in outputs:
        if out is None:
            first_cycle(word(), rng.randrange(8))
            continue
        f0, f1, w, c = out
        d = G.latc(c, (f0 + f1) & M32, w)
        first_cycle(f0, w)
        cycle(1, f1, w, c & M32, d & M32)
        pending = c >> 32, d >> 32
    first_cycle(0, 0)
    write_memh(cfg, "req.memh", req, 70)
    write_memh(cfg, "exp.memh", exp, 32)
    write_params(cfg, TB_N_ENT=len(req), TB_N_EXP=len(exp), TB_LAT=1, TB_N_CYC=len(req) + 64)


def gen_acc32(cfg):
    """req {en, f[32], c[32]} per cycle, exp d[32] for every record with en = 1"""
    rng = random.Random(0xACC3)
    req, exp = [], []
    for _ in range(600):
        en = rng.random() < 0.85
        f, c = rng.getrandbits(32), rng.getrandbits(32)
        req.append(pack((en, 1), (f, 32), (c, 32)))
        if en:
            exp.append((c + f) & M32)
    write_memh(cfg, "req.memh", req, 65)
    write_memh(cfg, "exp.memh", exp, 32)
    write_params(cfg, TB_N_ENT=len(req), TB_N_EXP=len(exp), TB_LAT=1, TB_N_CYC=len(req) + 64)


def gen_aes_pipe(cfg):
    """req {valid, key index[2], block[128], tag[12]} per cycle, exp {ciphertext[128], tag[12]}, 4 x 11 round keys"""
    rng = random.Random(zlib.crc32(cfg.encode()))
    rks = [A.expand_key(k) for k in (KAT[0][0], KAT[1][0], rng.getrandbits(128), rng.getrandbits(128))]
    assert all(A.aes128_enc_int(k, b) == c for k, b, c in KAT)
    req, exp, key = [], [], 0

    def emit(new_key, block):
        nonlocal key
        if new_key != key:  # the pipe drains before a new key
            req.extend([0] * 13)
            key = new_key
        tag = rng.getrandbits(12)
        req.append(pack((1, 1), (key, 2), (block, 128), (tag, 12)))
        exp.append(pack((A.aes128_enc_with_rks(rks[key], block), 128), (tag, 12)))

    emit(0, KAT[0][1])
    emit(1, KAT[1][1])
    emit(1, KAT[2][1])
    for _ in range(600):
        if rng.random() < 0.15:
            req.append(0)
        else:
            emit(rng.randrange(4) if rng.random() < 0.05 else key, rng.getrandbits(128))
    write_memh(cfg, "req.memh", req, 143)
    write_memh(cfg, "keys.memh", [rk for ks in rks for rk in ks], 128)
    write_memh(cfg, "exp.memh", exp, 140)
    write_params(
        cfg,
        TB_N_ENT=len(req),
        TB_N_EXP=len(exp),
        TB_N_KEYS=4,
        TB_TAG_W=12,
        TB_SBOX_IMPL=2,
        TB_LAT=G.AES_LAT,
        TB_N_CYC=len(req) + 64,
    )


def gen_aesavs(cfg):
    """vec {key[128], plaintext[128], ciphertext[128]}: the [ENCRYPT] records of the NIST AESAVS response files"""
    vec, counts = [], []
    for name in ("GFSbox", "KeySbox", "VarKey", "VarTxt", "MMT"):
        n, record, encrypt = len(vec), {}, False
        for line in open(AESAVS / f"ECB{name}128.rsp"):
            if line.startswith("["):
                encrypt = line.startswith("[ENCRYPT]")
            elif "=" in line and encrypt:
                field, value = (x.strip() for x in line.split("="))
                record[field] = value
                if field == "CIPHERTEXT":
                    key, plain, cipher = (record[k] for k in ("KEY", "PLAINTEXT", "CIPHERTEXT"))
                    vec += [
                        tuple(int(x, 16) for x in (key, plain[i : i + 32], cipher[i : i + 32]))
                        for i in range(0, len(plain), 32)
                    ]
        counts.append(len(vec) - n)
    assert all(A.aes128_enc_int(k, p) == c for k, p, c in vec)
    n_inst = 1 + sum(a[0] != b[0] for a, b in zip(vec, vec[1:]))
    write_memh(cfg, "vec.memh", [pack((k, 128), (p, 128), (c, 128)) for k, p, c in vec], 384)
    write_params(
        cfg,
        TB_N_VEC=len(vec),
        TB_N_INST=n_inst,
        TB_N_GFSBOX=counts[0],
        TB_N_KEYSBOX=counts[1],
        TB_N_VARKEY=counts[2],
        TB_N_VARTXT=counts[3],
        TB_N_MMT=counts[4],
        TB_SBOX_IMPL=2,
        TB_LAT=G.AES_LAT,
        TB_N_CYC=n_inst * (2 * G.AES_LAT + 8) + len(vec) + 256,
    )


def gen_keyexpand(cfg):
    """inst: 8 keys, exp: their 11 round keys"""
    rng = random.Random(zlib.crc32(cfg.encode()))
    keys = [KAT[0][0], KAT[1][0]] + [rng.getrandbits(128) for _ in range(6)]
    write_memh(cfg, "inst.memh", keys, 128)
    write_memh(cfg, "exp.memh", [rk for k in keys for rk in A.expand_key(k)], 128)
    write_params(cfg, TB_N_INST=len(keys), TB_SBOX_IMPL=2, TB_N_CYC=64 * len(keys) + 512)


def gen_latch_pool(cfg):
    write_params(cfg, TB_ENTRIES=4, TB_N_RAND=3000, TB_N_FULL=300, TB_N_CYC=3700)


def gen_context(cfg):
    write_params(cfg, TB_N_SM=132, TB_N_LAUNCH=400, TB_N_CYC=7200)


def gen_sm_core(cfg):
    """Draws of 32 blocks from the FIFO of each sub-partition, two rekeys, a new context at the end, and indexed draws.

    keys: K0, the two rekey keys, the key of the new context; sched: draws per sub-partition before each rekey;
    exp_pop, exp_pop2: blocks of the draws before and after the new context, by sub-partition and draw;
    idx {sub-partition[2], to latch, site[16], sequence[64], mask[32]}, idx_elem: 32 element registers per indexed draw,
    exp_idx: its 32 blocks. An active lane with an element >= 2^47 raises the range fault."""
    rng = random.Random(zlib.crc32(cfg.encode()))
    sm_id, pops, pops2, sched = 0x2B7, 14, 3, [4, 9]
    keys = [KAT[0][0]] + [rng.getrandbits(128) for _ in range(len(sched) + 1)]
    rks = [A.expand_key(k) for k in keys]
    exp_pop = []
    for s, p in itertools.product(range(4), range(pops)):
        rekeys = sum(a <= p for a in sched)
        first = G.stream_block_index(p, rekeys)
        exp_pop += [A.aes128_enc_with_rks(rks[rekeys], G.ctr_streamed(sm_id, s, first + j)) for j in range(32)]
    idx, idx_elem, exp_idx, faults = [], [], [], 0
    for _ in range(24):
        sp, to_latch, site, seq = (rng.randrange(4), rng.getrandbits(1), rng.getrandbits(16), rng.getrandbits(64))
        mask = rng.getrandbits(32) | 1 << rng.randrange(32)
        if rng.random() < 0.3:
            mask = M32
        idx.append(pack((sp, 2), (to_latch, 1), (site, 16), (seq, 64), (mask, 32)))
        out_of_range = rng.random() < 0.25
        base = rng.getrandbits(47) if rng.random() < 0.7 else (1 << 47) - 1 - rng.randrange(40)
        for lane in range(32):
            elem = base + lane
            if out_of_range and rng.random() < 0.2:
                elem |= 1 << 47 + rng.randrange(17)
            idx_elem.append(elem)
            faults += mask >> lane & 1 and elem >> 47 > 0
            exp_idx.append(A.aes128_enc_with_rks(rks[len(sched)], G.ctr_indexed(site, seq, elem & ((1 << 47) - 1))))
    exp_pop2 = [
        A.aes128_enc_with_rks(rks[-1], G.ctr_streamed(sm_id, s, j)) for s in range(4) for j in range(32 * pops2)
    ]
    write_memh(cfg, "keys.memh", keys, 128)
    write_memh(cfg, "sched.memh", sched, 8)
    write_memh(cfg, "exp_pop.memh", exp_pop, 128)
    write_memh(cfg, "idx.memh", idx, 115)
    write_memh(cfg, "idx_elem.memh", idx_elem, 64)
    write_memh(cfg, "exp_idx.memh", exp_idx, 128)
    write_memh(cfg, "exp_pop2.memh", exp_pop2, 128)
    write_params(
        cfg,
        TB_ENGINES=4,
        TB_SBOX_IMPL=2,
        TB_SM_ID=sm_id,
        TB_N_POPS=pops,
        TB_N_REKEY=len(sched),
        TB_N_KEYS=len(keys),
        TB_N_IDX=len(idx),
        TB_N_POPS2=pops2,
        TB_N_FAULT_LANES=faults,
        TB_N_CYC=512 * (pops + pops2) + 400 * len(idx) + 300 * len(sched) + 3000,
    )


GENERATORS = {
    "latc": gen_latc,
    "acc32": gen_acc32,
    "aesp_kat": gen_aes_pipe,
    "aesavs_kat": gen_aesavs,
    "keyexp": gen_keyexpand,
    "latch": gen_latch_pool,
    "ctx": gen_context,
    "csm_e4": gen_sm_core,
}

if __name__ == "__main__":
    GENERATORS[sys.argv[1]](sys.argv[1])
