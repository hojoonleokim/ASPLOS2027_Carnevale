"""Products with public weights.

Activations are split into eight and weights into two or three signed 8-bit limbs, which the kernels multiply with 8-bit
matrix instructions. If only a few outputs of a layer need the third limb, a second product computes them.
"""

import functools
from typing import NamedTuple, Optional

import torch
from torch import Tensor
from torch.utils.weak import WeakTensorKeyDictionary

from cryptorch.runtime import cuda, tuned
from cryptorch.runtime.protocol.operators import operator
from cryptorch.runtime.protocol.share import draw

EMPTY = torch.empty(0, dtype=torch.int64, device="cuda")
BIAS = 0x8080808080808080 - (1 << 64)  # the kernels add 128 to each limb of the activations
MAX_WIDE = 32
PLANES = 8


class Limbs(NamedTuple):
    planes: Tensor  # int8 [levels * N, K]
    offset: Tensor  # [N]
    levels: int


class Weight(NamedTuple):
    main: Limbs
    wide: Optional[Limbs] = None  # the outputs that need a third limb
    index: Optional[Tensor] = None  # their numbers; the first is repeated to a multiple of four
    count: int = 0


def _split(w):
    w = w.to("cuda", torch.int64)
    low = ((w + 128) & 255) - 128
    rest = (w - low) >> 8
    mid = ((rest + 128) & 255) - 128
    return low, mid, (rest - mid) >> 8


def _blocks(w):
    size = max(4, (1 << 25) // w.shape[1] // 4 * 4)
    return [slice(i, i + size) for i in range(0, w.shape[0], size)]


def _limbs(w, levels):
    planes = torch.empty(levels, *w.shape, dtype=torch.int8, device="cuda")
    offset = torch.zeros(w.shape[0], dtype=torch.int64, device="cuda")
    for rows in _blocks(w):
        for j, limb in enumerate(_split(w[rows])[:levels]):
            planes[j, rows] = limb.to(torch.int8)
            offset[rows] += limb.sum(1) << 8 * j
    return Limbs(planes.view(-1, w.shape[1]), offset * BIAS, levels)


def split(w, most=MAX_WIDE):
    """Limbs of w [N, K], which may be in host memory. Up to `most` outputs with a third limb get their own product."""
    wide = torch.cat([(_split(w[rows])[2] != 0).any(1) for rows in _blocks(w)]).nonzero()[:, 0]
    count = len(wide)
    if count == 0:
        return Weight(_limbs(w, 2))
    if count > most or 4 * count >= w.shape[0]:
        return Weight(_limbs(w, 3))
    index = torch.cat([wide, wide[:1].expand(-count % 4)])
    return Weight(_limbs(w, 2), _limbs(w[index.to(w.device)], 3), index, count)


prepare = functools.cache(split)
_activations = WeakTensorKeyDictionary()


def _decompose(x, permuted):
    """Limbs of the activations, once for all layers that read them. The kernels that truncate use a permuted order."""
    limbs = _activations.setdefault(x, {})
    key = x._version, permuted
    if key not in limbs:
        rows = x.reshape(-1, x.shape[-1]).contiguous()
        M, K = rows.shape
        limbs[key] = torch.empty(PLANES * M, K, dtype=torch.int8, device="cuda")
        if permuted:
            cuda.gemm_int.decompose_limbs_perm(rows, limbs[key], PLANES, M // 2)
        else:
            cuda.gemm_int.decompose_limbs(rows, limbs[key], PLANES)
    return limbs[key]


def _splits(M, K, N):
    """Parts of the inputs that the GPU sums up at the same time, for products with few rows"""
    if not (16 < M <= 256 and K >= 2048 and N <= 64):
        return -1
    tiles, parts = -(-M // 16), -(-K // 128)
    want = min(-(-3 * torch.cuda.get_device_properties().multi_processor_count // tiles), max(2, parts // 4), 64)
    return min(max(2, 1 << (want - 1).bit_length()), parts)


def _planes(a, rows):
    """a: the limbs, or the shares themselves, which some kernels split"""
    return PLANES if a.dtype == torch.int64 else a.shape[0] // rows


def _multiply(limbs, w, out, k=0, bias=None, residual=None, seed=(0, None, 0), permuted=False, splits=-1):
    """out = limbs * w, or limbs * w / 2^k + bias + residual"""
    (M, N), K = out.shape, limbs.shape[1]
    B, offset, levels = w
    planes = _planes(limbs, M)
    half = M // 2 if k else 0
    size = M, K, N, planes, levels, k
    both = [EMPTY if t is None else t for t in (bias, residual)]
    if limbs.dtype == torch.int64 and levels == 3:
        return cuda.dlin_tc.dlin_tc_lv3_exact_ts1(limbs, B, offset, out, bias, residual, *size, 1, *seed)
    if cuda.HOPPER and M == levels == 2 and K % 128 == N % 8 == 0:
        return cuda.dlin_tc.dlin_tc_exact_ts1(limbs, B, offset, out, *both, *size, half, *seed)
    if cuda.HOPPER and permuted and M >= 256 and K % 128 == N % 128 == 0:
        return tuned.multiply(limbs, w, out, k, bias, residual, *seed) or cuda.gemm_wgmma.matmul_s8limb_exact_wg_ts1(
            limbs, B, offset, out, *both, *size, half, seed[0], 1, *seed[1:]
        )
    place = seed[0], int(permuted), *seed[1:]
    if cuda.HOPPER and planes == PLANES and K % 64 == 0:
        done = cuda.gemm_wgmma.matmul_s8limb_exact_sk_wg(limbs, B, offset, out, *both, *size, half, *place)
        if done:
            return True
    kernels = cuda.gemm_int
    kernels.set_s8_splitk_override(splits)
    if k and residual is not None:
        done = kernels.matmul_s8limb_exact_bias_res_ts1(limbs, B, offset, out, *both, *size, half, *place)
    elif k:
        done = kernels.matmul_s8limb_exact_bias_ts1(limbs, B, offset, out, bias, *size, half, *place)
    elif residual is not None:
        done = kernels.matmul_s8limb_exact_bias_res(limbs, B, offset, out, *both, *size, 0)
    else:
        done = kernels.matmul_s8limb_exact(limbs, B, offset, out, *size)
    kernels.set_s8_splitk_override(-1)
    if k and not done:  # the kernel for this shape does not truncate
        (seed,), b, o = draw()
        y = cuda.ts.ts_ep(out.reshape(-1), k, 2, seed, bias, residual, N, device_seeds=b, seed_offset=o)
        out.set_(y.reshape(M, N))
    return True


def _multiply_wide(limbs, weight, out, k=0, bias=None, residual=None, seed=(0, None, 0)):
    """The outputs of a layer that need the third limb"""
    B, offset, levels = weight.wide
    (M, N), K, count = out.shape, limbs.shape[1], len(weight.index)
    size = weight.index, weight.count, M, K, count, N, _planes(limbs, M), levels, k
    both = [EMPTY if t is None else t for t in (bias, residual)]
    if M == 2:
        return cuda.dlin_tc.dlin_tc_lv3_scatter_ts1(limbs, B, offset, out, bias, residual, *size, 1, *seed)
    half = M // 2 if k else 0
    if cuda.HOPPER and limbs.shape[0] == PLANES * M and K % 64 == 0:
        multiply = cuda.gemm_wgmma.matmul_s8limb_exact_sk_wg_scatter
        if multiply(limbs, B, offset, out, *both, *size, half, *seed):
            return True
    return cuda.gemm_int.matmul_s8limb_exact_scatter(limbs, B, offset, out, *both, *size, half, *seed)


def _check(done):
    if not done:
        raise NotImplementedError("no kernel for this product")


@functools.cache
def _pack(w):
    """Weights for the kernels of BERT"""
    weight = prepare(w)
    if weight.wide is None:
        return cuda.nonllm_tc.bert_main_pack_bcat(weight.main.planes, *w.shape), None, None
    return cuda.nonllm_tc.bert_main_prep_w_mixed(w.contiguous())[:3]


@functools.cache
def _padded(w):
    """Limbs of w with a multiple of eight outputs"""
    return split(torch.nn.functional.pad(w, (0, 0, 0, -w.shape[0] % 8)), 0).main


@functools.cache
def _transposed(w):
    return w.t().contiguous()


def _classifier(rows, w, k, bias, seed):
    """Layers with few outputs"""
    (M, K), N = rows.shape, w.shape[0]
    if not cuda.HOPPER:
        out = torch.empty(M, N, dtype=torch.int64, device="cuda")
        _check(cuda.gemm_int.matmul64_nodiv(rows, _transposed(w), out, M, K, N))
        s, b, o = seed
        return cuda.ts.ts_ep(out.reshape(-1), k, 2, s, bias, None, N, device_seeds=b, seed_offset=o).reshape(M, N)
    limbs = _padded(w)
    size = len(limbs.offset)
    bias = torch.nn.functional.pad(bias, (0, size - N))
    out = torch.empty(M, size, dtype=torch.int64, device="cuda")
    _check(_multiply(_decompose(rows, False), limbs, out, k, bias, None, seed))
    return out[:, :N].contiguous()


def _linear(x, w, k, bias, residual=None):
    """x * w^T / 2^k + bias + residual"""
    N, K = w.shape
    rows = x.reshape(-1, K).contiguous()
    M = rows.shape[0]
    bias = bias.reshape(N)
    residual = None if residual is None else residual.reshape(M, N).contiguous()
    (seed,), *place = draw()
    seed = (seed, *place)
    if N % 4:
        out = _classifier(rows, w, k, bias, seed)
        return out if residual is None else out + residual
    out = torch.empty(M, N, dtype=torch.int64, device="cuda")
    if cuda.HOPPER and not cuda.LLM and M % 64 == K % 32 == N % 32 == 0:
        pack, wide, index = _pack(w)
        _check(cuda.nonllm_tc.bert_main_kouter(rows, pack, out, bias, residual, k, *seed, 0, wide, index) == 2)
        return out
    weight = prepare(w)
    args = k, bias, residual, seed
    if cuda.HOPPER and cuda.LLM and M == 2 and weight.main.levels == 2 and K % 128 == N % 8 == 0:
        _check(cuda.dlin_tc.dlin_direct(rows, *weight.main[:2], out, bias, residual, K, N, k, *seed))
    elif M == 2 and weight.main.levels == 3:
        _check(_multiply(rows, weight.main, out, *args))
    else:
        permuted = M >= 64 and M % 16 == 0
        _check(_multiply(_decompose(x, permuted), weight.main, out, *args, permuted))
    if weight.wide is not None:
        (seed,), *place = draw()
        _replace_wide(x, rows, weight, out, k, bias, residual, (seed, *place))
    return out


def _replace_wide(x, rows, weight, out, k, bias, residual, seed):
    M = len(out)
    if _multiply_wide(rows if M == 2 else _decompose(x, False), weight, out, k, bias, residual, seed):
        return
    columns = weight.index
    part = torch.empty(M, len(columns), dtype=torch.int64, device="cuda")
    permuted = M >= 64 and M % 16 == 0
    residual = None if residual is None else residual.index_select(1, columns).contiguous()
    bias = bias.index_select(0, columns)
    splits = _splits(M, rows.shape[1], len(columns))
    _check(_multiply(_decompose(x, permuted), weight.wide, part, k, bias, residual, seed, permuted, splits))
    out.index_copy_(1, columns[: weight.count], part[:, : weight.count])


@operator("linear_div_bias")
def linear(x: Tensor, w: Tensor, k: int, bias: Tensor) -> Tensor:
    return _linear(x, w, k, bias).reshape(*x.shape[:-1], w.shape[0])


@operator("linear_div_bias_res")
def linear_residual(x: Tensor, w: Tensor, k: int, bias: Tensor, residual: Tensor) -> Tensor:
    return _linear(x, w, k, bias, residual).reshape(*x.shape[:-1], w.shape[0])


def lookup(limbs, weight, out, first, splits):
    """Add limbs * weight to out. No truncation: used for the products with a selected row of an embedding table."""
    if weight.wide is None:
        return _check(_multiply(limbs, weight.main, out, residual=None if first else out, splits=splits))
    part = torch.empty_like(out)
    _check(_multiply(limbs, weight.main, part, splits=splits))
    K, columns = limbs.shape[1], weight.index
    few = _splits(out.shape[0], K, len(columns))
    if not _multiply_wide(limbs, weight, part):
        wide = torch.empty(out.shape[0], len(columns), dtype=torch.int64, device="cuda")
        _check(_multiply(limbs, weight.wide, wide, splits=few))
        part.index_copy_(1, columns[: weight.count], wide[:, : weight.count])
    if first:
        out.copy_(part)
    else:
        out.add_(part)
