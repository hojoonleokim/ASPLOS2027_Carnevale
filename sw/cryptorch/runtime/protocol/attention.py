"""Softmax and the matrix products of attention. Tensors are [2 * batch, heads, rows, columns]."""

import functools
from typing import List, Optional

import torch
from torch import Tensor

from cryptorch.runtime import cuda
from cryptorch.runtime.protocol.nonlinear import RECIPROCAL, ltz, reciprocal_positive
from cryptorch.runtime.protocol.operators import declare, operator
from cryptorch.runtime.protocol.share import S, draw, mul

MASKED = -10000 * S  # the score of a masked position
MAX_COLUMNS = cuda.amax.amax_max_sk() if cuda.HOPPER else 4096

declare("matmul(Tensor x, Tensor y) -> Tensor")


def _comparison(dropped):
    """Bits of a comparison in softmax, several comparisons in one word, low bits that are dropped"""
    return (32, False, 0) if cuda.LLM else (8, True, dropped)


def _tournament(x):
    while x.shape[1] > 1:
        m = x.shape[1] // 2
        a, b, rest = x.split([m, m, x.shape[1] % 2], 1)
        x = torch.cat([a + mul(ltz(a - b), b - a), rest], 1)
    return x


def row_maximum(x, comparison, mask=None, group=0, queries=1, causal=False):
    """Maximum of each row; `group` rows of x (all heads and queries of one input) use `queries` rows of the mask"""
    columns = x.shape[1]
    size = 1 << (columns - 1).bit_length()
    if mask is not None and (size != columns or size > MAX_COLUMNS):
        x, mask, group = (x.view(mask.shape[0], group, columns) + mask.unsqueeze(1)).view(-1, columns), None, 0
    if columns > MAX_COLUMNS:
        return _tournament(x)
    if size != columns:
        x = torch.cat([x, x[:, :1].expand(-1, size - columns)], 1)
    seeds, b, o = draw(2 * (size.bit_length() - 1))
    return cuda.amax.amax_fused(x.contiguous(), *comparison, seeds, True, mask, group, queries, b, o, causal=causal)


@operator("amax")
def maximum(x: Tensor, dims: List[int], keepdim: bool) -> Tensor:
    x = x.movedim(dims[0], -1)
    out = row_maximum(x.reshape(-1, x.shape[-1]), (32, True, 0)).reshape(*x.shape[:-1], 1).movedim(-1, dims[0])
    return out if keepdim else out.squeeze(dims[0])


def _softmax(x, T, mask=None, starts=None, amfree=False, normalize=True, inplace=False):
    """exp(x - max) and the reciprocal of its sum, or their product; amfree: without access to masked positions"""
    columns = x.shape[-1]
    x2 = x.reshape(-1, columns).contiguous()
    group, queries = (0, 1) if mask is None else (x.shape[1] * x.shape[2], mask.shape[2])
    causal = queries > 1
    mask = None if mask is None or amfree else mask.reshape(-1, columns).contiguous()
    largest = row_maximum(x2, _comparison(16), mask, group, queries, causal)
    seeds, b, o = draw(2)
    last = draw() if normalize else None
    limit = min(600, 2 << T) * S
    options = dict(causal=causal, starts=starts if causal else None, device_seeds=b, seed_offset=o, inplace=inplace)
    exps, sums = cuda.softmax.softmax_exp_sum_masked(
        x2, largest.contiguous(), T, S, limit, *_comparison(18), *seeds, True, mask, group, queries, **options
    )
    factors = reciprocal_positive(sums)
    if not normalize:
        return exps.reshape(x.shape), factors.reshape(*x.shape[:-1], 1)
    (seed,), b, o = last
    return cuda.softmax.softmax_normalize(exps, factors, S, seed, device_seeds=b, seed_offset=o).reshape(x.shape)


@operator("softmax")
def softmax(x: Tensor, dim: int, T: int) -> Tensor:
    return _softmax(x, T)


@operator("softmax_am")
def softmax_masked(x: Tensor, mask: Tensor, dim: int, T: int, starts: Optional[Tensor] = None) -> Tensor:
    return _softmax(x, T, mask, starts)


@operator("softmax_unnorm")
def softmax_parts(x: Tensor, dim: int, T: int) -> tuple[Tensor, Tensor]:
    if not (cuda.HOPPER and x.shape[-1] == 128 and not cuda.LLM):
        return _softmax(x, T, normalize=False)
    rows, limit = x.reshape(-1, 128).contiguous(), min(600, 2 << T) * S
    seeds, b, o = draw(30)
    exps, factors = cuda.softmax.softmax_bert128_fused(
        rows, T, S, limit, 8, 16, 8, 18, True, *RECIPROCAL, 16, 1, S // 2, seeds, device_seeds=b, seed_offset=o
    )
    return exps.reshape(x.shape), factors.reshape(*x.shape[:-1], 1)


@operator("softmax_unnorm_am_", mutates=["x"])
def softmax_parts_masked_(
    x: Tensor, mask: Tensor, dim: int, T: int, starts: Optional[Tensor] = None, amfree: bool = False
) -> Tensor:
    """The exponentials take the place of the scores"""
    return _softmax(x, T, mask, starts, amfree, normalize=False, inplace=True)[1]


@functools.cache
def _masked_score():
    return torch.tensor([MASKED], device="cuda")


def _product(x, y, repeat, causal, starts):
    h, G, M, K, N = x.shape[0] // 2, *x.shape[1:], y.shape[-1]
    if repeat > 1 and not causal and repeat * M <= 32:
        return _product(x.reshape(2 * h, G // repeat, repeat * M, K), y, 1, 0, None)
    (r, s), b, o = draw(2)
    x, scores = x.contiguous(), y.stride(-1) != 1  # scores: Q * K^T
    if cuda.HOPPER and M >= 128 and M % 64 == K % 128 == N % 128 == 0:
        causal = causal if M % 128 == 0 and (N if scores else K) >= M else 0
        first = starts.view(h, 1).expand(h, G).contiguous().view(-1) if causal else None
        if not scores:
            return cuda.llm_sw_tc.pv_kouter_exact(x, y.contiguous(), r, s, b, o, causal, first)
        key = y.transpose(-1, -2).contiguous()
        if M == 128:
            return cuda.llm_sw_tc.qk_kouter_exact(x, key, r, s, b, o, causal, first)
        fill = _masked_score() if causal == 3 else None
        return cuda.bmm_tc_wgmma_packed.bmm_tc_wgmma_qk_hpc_raw(x, key, r, s, b, o, causal, first, fill)
    fits = M >= 128 and N == 128 and K % 32 == 0 and K <= 16352 and repeat & (repeat - 1) == 0
    if not cuda.HOPPER and not scores and fits:
        return cuda.bmm_tc.bmm_tc_pv_hpc_raw(x, y.contiguous(), r, s, b, o)
    if cuda.HOPPER and cuda.bmm_tc_dec.bmm_tc_dec_supported(x, y):
        kernel = cuda.bmm_tc_dec.bmm_tc_dec_hpc
    else:
        kernel = cuda.bmm_pini.bmm_direct_hpc
    return kernel(x, y, r, s, b, o)[0]


@operator("matmul_div")
def matmul(
    x: Tensor,
    y: Tensor,
    scale: int,
    factor: int = 0,
    scale2: int = 1,
    repeat: int = 1,
    causal: int = 0,
    starts: Optional[Tensor] = None,
) -> Tensor:
    """x @ y / scale, or x @ y / scale * factor / scale2. Each head of y serves `repeat` heads of x.

    causal: 1: scores, 2: x is the softmax of causal scores, 3: scores without the blocks that are completely masked
    """
    h, G, M, K, N = x.shape[0] // 2, *x.shape[1:], y.shape[-1]
    k, k2 = scale.bit_length() - 1, scale2.bit_length() - 1
    if cuda.HOPPER and 64 in (K, N) and cuda.nonllm_tc.bmm_h64_supported(h, G, M, K, N):
        seeds, b, o = draw(4 if k2 else 3)
        r, s, t, t2 = (*seeds, 0)[:4]
        return cuda.nonllm_tc.bmm_h64_tc(x, y, r, s, b, o, k, k2, factor, t, t2)[0].view(2 * h, G, M, N)
    z = _product(x, y, repeat, causal, starts).reshape(2 * h, G, M, N).contiguous()
    seeds, b, o = draw(2 if k2 else 1)
    t, t2 = (*seeds, 0)[:2]
    if causal == 3:
        options = dict(starts=starts, device_seeds=b, seed_offset=o, inplace=True, mode=2)
        return cuda.llm_sw_tc.ts_pub_causal(z, k, t, factor, scale2, t2, G, M, N, MASKED, **options)
    out = cuda.ts.ts_pub(z.reshape(-1), k, t, factor, scale2, t2, device_seeds=b, seed_offset=o, inplace=True)
    return out.view(z.shape)


@operator("kv_append", mutates=["cache"])
def kv_append(cache: Tensor, new: Tensor) -> None:
    """The last position of the cache"""
    cache.narrow(2, cache.shape[2] - 1, 1).copy_(new)
