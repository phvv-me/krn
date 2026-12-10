import math

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup

from tests.bench.common.py.torch_attention import checked, tensors
from tests.bench.common.py.triton_grid import grids, tile_id


@triton.jit
def _forward(
    q_ptr,
    k_ptr,
    v_ptr,
    states,
    stats,
    M: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    P: tl.constexpr,
    CHUNK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SCALE: tl.constexpr,
    FIRST: tl.constexpr,
):
    program = tile_id(FIRST)
    row_tiles = triton.cdiv(M, BM)
    group = program // row_tiles
    head, part = group // P, group % P
    rows = (program % row_tiles) * BM + tl.arange(0, BM)
    dims = tl.arange(0, D)
    q = tl.load(q_ptr + (head * M + rows[:, None]) * D + dims[None, :], rows[:, None] < M, 0)
    hi = tl.full((BM,), -float("inf"), tl.float32)
    total = tl.full((BM,), 0, tl.float32)
    acc = tl.full((BM, D), 0, tl.float32)
    for tile in range(triton.cdiv(CHUNK, BN)):
        keys = part * CHUNK + tile * BN + tl.arange(0, BN)
        valid = (keys < N) & (keys < (part + 1) * CHUNK)
        k = tl.load(k_ptr + (head * N + keys[:, None]) * D + dims[None, :], valid[:, None], 0)
        v = tl.load(v_ptr + (head * N + keys[:, None]) * D + dims[None, :], valid[:, None], 0)
        scores = tl.where(valid[None, :], tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE, -float("inf"))
        peak = tl.maximum(hi, tl.max(scores, 1))
        old = tl.exp(hi - peak)
        weights = tl.exp(scores - peak[:, None])
        total = total * old + tl.sum(weights, 1)
        rounded = weights.to(v.dtype)
        acc = tl.dot(rounded, v, acc * old[:, None], input_precision="ieee")
        if v.dtype == tl.bfloat16:
            residual = (weights - rounded.to(tl.float32)).to(v.dtype)
            acc = tl.dot(residual, v, acc, input_precision="ieee")
        hi = peak
    state = (head * M + rows) * P + part
    if P > 1:
        tl.store(stats + 2 * state, hi, rows < M)
        tl.store(stats + 2 * state + 1, total, rows < M)
    else:
        acc = acc / total[:, None]
    tl.store(states + state[:, None] * D + dims[None, :], acc, rows[:, None] < M)


@triton.jit
def _merge(states, stats, out, P: tl.constexpr, D: tl.constexpr, BP: tl.constexpr, FIRST: tl.constexpr):
    row = tile_id(FIRST)
    dims = tl.arange(0, D)
    high = -float("inf")
    total = 0.0
    value = tl.full((D,), 0, tl.float32)
    for tile in range(triton.cdiv(P, BP)):
        parts = tile * BP + tl.arange(0, BP)
        ix = row * P + parts
        highs = tl.load(stats + 2 * ix, parts < P, -float("inf"))
        masses = tl.load(stats + 2 * ix + 1, parts < P, 0)
        vec = tl.load(states + ix[:, None] * D + dims[None, :], parts[:, None] < P, 0)
        peak = tl.maximum(high, tl.max(highs, 0))
        old = tl.exp(high - peak)
        weights = tl.exp(highs - peak)
        total = total * old + tl.sum(masses * weights, 0)
        value = value * old + tl.sum(vec * weights[:, None], 0)
        high = peak
    tl.store(out + row * D + dims, value / total)


def attention(q, k, v):
    b, h, m, d = q.shape
    n = k.shape[2]
    chunk = min(256, n) if m == 1 else n
    parts = triton.cdiv(n, chunk)
    out = torch.empty_like(q)
    states = torch.empty((b * h, m, parts, d), device=q.device, dtype=torch.float32) if parts > 1 else out
    stats = torch.empty((b * h, m, parts, 2), device=q.device, dtype=torch.float32) if parts > 1 else out
    for grid, first in grids(triton.cdiv(m, 16) * b * h * parts):
        _forward[grid](q, k, v, states, stats, m, n, d, parts, chunk, 16, 32, 1 / math.sqrt(d), first)
    if parts > 1:
        for grid, first in grids(b * h * m):
            _merge[grid](states, stats, out, parts, d, 16, first)
    return out


@setup
@pytest.mark.usefixtures("cuda_device")
def check(data, bench):
    checked(data, bench(attention)(*tensors(data)))
