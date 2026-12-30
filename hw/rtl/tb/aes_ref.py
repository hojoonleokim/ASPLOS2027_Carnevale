"""AES-128 encryption (FIPS-197). Keys, blocks and round keys are 128-bit integers in big-endian byte order."""

RCON = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36]


def gf_mul(a, b):
    """product in GF(2^8) modulo x^8 + x^4 + x^3 + x + 1"""
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1
        if a & 0x100:
            a ^= 0x11B
        b >>= 1
    return r


def sub_byte(a):
    inv = 1
    for _ in range(254):  # a^254 is the inverse of a
        inv = gf_mul(inv, a)
    s = 0x63
    for i in range(5):  # affine map
        s ^= ((inv << i) | (inv >> (8 - i))) & 0xFF
    return s


SBOX = [sub_byte(a) for a in range(256)]


def expand_key(key):
    """the 11 round keys"""
    rks = [key]
    for rcon in RCON:
        w = [(rks[-1] >> s) & 0xFFFFFFFF for s in (96, 64, 32, 0)]
        rot = ((w[3] << 8) | (w[3] >> 24)) & 0xFFFFFFFF
        t = int.from_bytes(bytes(SBOX[b] for b in rot.to_bytes(4, "big")), "big") ^ (rcon << 24)
        for i in range(4):
            t ^= w[i]
            w[i] = t
        rks.append(w[0] << 96 | w[1] << 64 | w[2] << 32 | w[3])
    return rks


def round_(state, rk, last):
    s = state.to_bytes(16, "big")
    out = []
    for c in range(4):
        a = [SBOX[s[r + 4 * ((c + r) % 4)]] for r in range(4)]  # SubBytes, ShiftRows
        if not last:  # MixColumns
            a = [gf_mul(a[r], 2) ^ gf_mul(a[(r + 1) % 4], 3) ^ a[(r + 2) % 4] ^ a[(r + 3) % 4] for r in range(4)]
        out += a
    return int.from_bytes(bytes(out), "big") ^ rk


def aes128_enc_with_rks(rks, block):
    s = block ^ rks[0]
    for i in range(1, 11):
        s = round_(s, rks[i], i == 10)
    return s


def aes128_enc_int(key, block):
    return aes128_enc_with_rks(expand_key(key), block)
