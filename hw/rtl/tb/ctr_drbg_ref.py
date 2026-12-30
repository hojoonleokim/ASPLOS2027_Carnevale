"""CTR_DRBG with AES-128 and no derivation function (SP 800-90A Rev. 1, 10.2.1), and the NIST CAVP response files."""

import re
from pathlib import Path

import aes_ref as A

MASK128 = (1 << 128) - 1
CAVP = Path(__file__).resolve().parent / "vectors/cavp"


class CtrDrbg:
    def __init__(self):
        self.K = self.V = self.reseed_counter = 0

    def _blocks(self, n):
        out = []
        for _ in range(n):
            self.V = (self.V + 1) & MASK128
            out.append(A.aes128_enc_int(self.K, self.V))
        return out

    def _update(self, data):
        k, v = self._blocks(2)
        self.K, self.V = k ^ (data >> 128), v ^ (data & MASK128)

    def instantiate(self, entropy, personalization=0):
        self.K = self.V = 0
        self.reseed(entropy, personalization)

    def reseed(self, entropy, additional=0):
        self._update(entropy ^ additional)
        self.reseed_counter = 1

    def generate(self, n, additional=None):
        """n blocks; additional = None: no additional input, else a 256-bit integer"""
        if additional is not None:
            self._update(additional)
        out = self._blocks(n)
        self._update(additional or 0)
        self.reseed_counter += 1
        return out


def parse_cavp(kind):
    """[(parameters, counts)] of the [AES-128 no df] sections; an empty value is 0"""
    sections, wanted = [], False
    for line in open(CAVP / f"drbgvectors_{kind}/CTR_DRBG.rsp"):
        line = line.strip()
        parameter = re.fullmatch(r"\[(\w+) = (\w+)\]", line)
        if parameter and wanted:
            sections[-1][0][parameter[1]] = parameter[2]
        elif line.startswith("[") and not parameter:
            wanted = line == "[AES-128 no df]"
            if wanted:
                sections.append(({}, []))
        elif wanted and "=" in line:
            name, value = (x.strip() for x in line.split("="))
            if name == "COUNT":
                sections[-1][1].append({"AdditionalInput": []})
            elif name == "AdditionalInput":
                sections[-1][1][-1][name].append(int(value or "0", 16))
            else:
                sections[-1][1][-1][name] = int(value or "0", 16)
    return sections
