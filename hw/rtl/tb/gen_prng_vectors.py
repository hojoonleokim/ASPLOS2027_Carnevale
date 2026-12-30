#!/usr/bin/env python3
"""Test vectors of the S-boxes and of the CTR_DRBG.

usage: python3 gen_prng_vectors.py sbox|drbg <folder>      (writes <folder>/<config>/*.memh and params.svh)
"""

import random
import sys

import aes_ref as A
import ctr_drbg_ref as D
from gen_carnevale_vectors import pack, write_memh, write_params

INSTANTIATE, RESEED, GENERATE, END = range(4)


def gen_sbox():
    write_memh("sbox", "sbox.memh", A.SBOX, 8)
    write_params("sbox", TB_N=256)


def gen_drbg():
    """script {op[4], additional input valid, compare, 0[2], blocks[16], entropy[256], additional input[256],
    reseed counter[48]}; exp: blocks of the GENERATE commands with compare = 1"""
    script, exp, n = [], [], 0

    def command(op, valid=0, compare=0, blocks=0, entropy=0, additional=0, counter=0):
        script.append(
            pack(
                (op, 4),
                (valid, 1),
                (compare, 1),
                (0, 2),
                (blocks, 16),
                (entropy, 256),
                (additional, 256),
                (counter, 48),
            )
        )

    for kind in ("no_reseed", "pr_false"):
        for parameters, counts in D.parse_cavp(kind):
            personalized, added = (int(parameters[k]) > 0 for k in ("PersonalizationStringLen", "AdditionalInputLen"))
            blocks = int(parameters["ReturnedBitsLen"]) // 128
            for c in counts[:3]:
                ref = D.CtrDrbg()
                ref.instantiate(c["EntropyInput"], c["PersonalizationString"])
                command(
                    INSTANTIATE,
                    personalized,
                    entropy=c["EntropyInput"],
                    additional=c["PersonalizationString"],
                    counter=1,
                )
                if kind == "pr_false":
                    ref.reseed(c["EntropyInputReseed"], c["AdditionalInputReseed"])
                    command(
                        RESEED, added, entropy=c["EntropyInputReseed"], additional=c["AdditionalInputReseed"], counter=1
                    )
                for i, additional in enumerate(c["AdditionalInput"]):  # NIST gives the output of the second command
                    out = ref.generate(blocks, additional if added else None)
                    command(GENERATE, added, i, blocks, additional=additional, counter=2 + i)
                assert pack(*((b, 128) for b in out)) == c["ReturnedBits"]
                exp += out
                command(END, counter=3)
                n += 1

    ref = D.CtrDrbg()  # requests of 1 and 0 blocks, and an additional input of zeros
    entropy = random.Random(7).getrandbits(256)
    ref.instantiate(entropy)
    command(INSTANTIATE, entropy=entropy, counter=1)
    for i, (blocks, additional) in enumerate(((1, None), (0, None), (3, 0))):
        exp += ref.generate(blocks, additional)
        command(GENERATE, additional is not None, blocks > 0, blocks, counter=2 + i)
    command(END, counter=4)
    write_memh("drbg", "script.memh", script, 584)
    write_memh("drbg", "exp.memh", exp, 128)
    write_params(
        "drbg", TB_N_SCRIPT=len(script), TB_N_EXP=len(exp), TB_N_COUNTS=n + 1, TB_SBOX_IMPL=2, TB_RESEED_LOG2=32
    )


if __name__ == "__main__":
    {"sbox": gen_sbox, "drbg": gen_drbg}[sys.argv[1]]()
