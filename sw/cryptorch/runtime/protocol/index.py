"""Secret indices: shares of a token or class number modulo the number of rows of a table."""

from typing import Optional

import torch
from torch import Tensor

from cryptorch.runtime import cuda
from cryptorch.runtime.protocol import limbs
from cryptorch.runtime.protocol.operators import fake, operator
from cryptorch.runtime.protocol.share import draw, uniform


@operator("encrypt_index")
def encrypt_index(ids: Tensor, rows: int) -> Tensor:
    """Shares that add up to ids modulo rows"""
    rest = (1 << 64) % rows
    r = uniform(ids.shape)
    if rest:  # draw the few values again that would make the remainder uneven
        r = torch.where((r < 0) & (r >= -rest), uniform(ids.shape), r)
    share = torch.remainder(r, rows)
    if rest:
        share = torch.where(r < 0, torch.remainder(share + rest, rows), share)
    return torch.cat([torch.remainder(ids - share, rows), share])


@operator("embed")
def embed(ids: Tensor, w: Tensor, real: Optional[Tensor] = None, pad_id: int = -1) -> Tensor:
    """Embedding of public token numbers; positions that are not real get the row pad_id, or zeros"""
    h = torch.nn.functional.embedding(ids, w)
    if real is None:
        return h
    m = real.unsqueeze(-1).to(h.dtype)
    return h * m if pad_id < 0 else h * m + (1 - m) * w[pad_id]


@fake("embed")
def _(ids, w, real=None, pad_id=-1):
    return w.new_empty((*ids.shape, w.shape[1]))


CHUNK = 32768  # rows of the table that one kernel multiplies
TOKENS = 256
_tables = {}


def prepare_table(w):
    """Limbs of the columns of w, for each part of the rows. w may be in host memory."""
    if w not in _tables:
        parts = [w[i : i + CHUNK] for i in range(0, len(w), CHUNK)]
        parts[-1] = torch.nn.functional.pad(parts[-1], (0, 0, 0, -len(w) % 16))
        bits = int(w.abs().max()).bit_length() + 1
        _tables[w] = bits, [limbs.split(p.t()) for p in parts]
    return _tables[w]


def _splits(rows, outputs, planes):
    if planes == 8 and (rows <= 8 or rows == 16):
        return -1
    limits = {512: 16, 768: 8, 1536: 4} if outputs <= 1024 else {128: 8, 320: 4, 640: 2}
    return next((v for n, v in limits.items() if rows <= n), 2 if outputs <= 1024 else 0)


@operator("embed_masked")
def embed_masked(w: Tensor, ids: Tensor, real: Optional[Tensor] = None, pad_id: int = -1) -> Tensor:
    """Embedding of secret token numbers: the shares of a one-hot vector times the whole table"""
    (seed, lift), b, o = draw(2)
    bits, parts = prepare_table(w)
    width = max(16, -(-bits // 8) * 8)  # the product is computed modulo 2^width and then lifted to 64 bits
    L, H = w.shape
    first, second = ids.reshape(2, -1)
    out = []
    for i in range(0, len(first), TOKENS):
        i0, i1 = first[i : i + TOKENS].contiguous(), second[i : i + TOKENS].contiguous()
        n = len(i0)
        planes = width // 8 if cuda.HOPPER and n == 1 or not (n <= 4 or n == 8) else 8
        onehot = torch.empty(n, -(-L // 16) * 16, dtype=torch.int32, device="cuda")
        cuda.embed.embed_stage_a(i0, i1, onehot, L, seed, i, width, b, o)
        total = torch.empty(2 * n, H, dtype=torch.int64, device="cuda")
        for j, part in enumerate(parts):
            K = part.main.planes.shape[1]
            bits8 = torch.empty(planes * 2 * n, K, dtype=torch.int8, device="cuda")
            cuda.embed.embed_stage_b(onehot, i1, bits8, L, j * CHUNK, seed, i, 2 * n, True, planes, width, b, o)
            limbs.lookup(bits8, part, total, j == 0, _splits(2 * n, H, planes))
        shares = torch.empty(2, n, H, dtype=torch.int64, device="cuda")
        halves = total[:n].contiguous(), total[n:].contiguous()
        cuda.embed.embed_lift(*halves, *shares, width, bits, lift, i, b, o + 1 if b is not None else 0)
        out.append(shares)
    out = torch.cat(out, 1)
    if real is not None:
        pad = torch.zeros(2, 1, H, dtype=torch.int64, device="cuda")
        if pad_id >= 0:
            pad[0] = w[pad_id]
        out = torch.where(real.reshape(1, -1, 1).bool(), out, pad)
    return out.view(*ids.shape, H)


SMALL = 64


@operator("argmax_head")
def argmax_head(x: Tensor, labels: Tensor, L: int, topk: int) -> Tensor:
    """Shares of the class with the largest score modulo L (0: 2^64), and of 1 if the label is among the best topk"""
    x = x.contiguous()
    size = max(2, 1 << (x.shape[1] - 1).bit_length())
    labels = labels.reshape(-1)
    out = torch.empty(x.shape[0], 2 if topk else 1, dtype=torch.int64, device="cuda")
    seeds, b, o = draw(5)
    cuda.argmax.argmax_head(x, labels, out, size, L, (1 << 64) % L if L else 0, topk, *seeds, b, o)
    return out


@operator("argmax_masked")
def argmax(x: Tensor, L: int) -> Tensor:
    """Shares of the class with the largest score modulo L"""
    rows, columns = x.shape
    if columns <= SMALL:
        return argmax_head(x, x.new_empty(0), L, 0)
    group = 1024
    best, index = torch.empty(2, rows, -(-columns // group), dtype=torch.int64, device="cuda")
    out = torch.empty(rows, 1, dtype=torch.int64, device="cuda")
    seeds, b, o = draw(5)
    cuda.argmax.argmax_level1(x.contiguous(), best, index, group, *seeds[:2], b, o)
    cuda.argmax.argmax_level2(best, index, out, columns, L, (1 << 64) % L if L else 0, *seeds[2:], b, o + 2)
    return out
