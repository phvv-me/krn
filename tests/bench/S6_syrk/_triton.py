from functools import partial

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

from tests.bench.common.py.dense_operand import dense
from tests.bench.common.py.torch_rows import compressed

from . import common


@triton.jit
def _gram(columns, values, out, M: tl.constexpr, K: tl.constexpr, SIDE: tl.constexpr, TILE: tl.constexpr):
    p, q = tl.program_id(0), tl.program_id(1)
    if p < q:
        return
    i = p * TILE + tl.arange(0, TILE)
    j = q * TILE + tl.arange(0, TILE)
    lanes = tl.arange(0, 16)
    total = tl.full((TILE, TILE), 0, tl.float32)
    for band in range(K // 16):
        k = band * 16 + lanes
        if SIDE == -1:
            left_at = k[None, :] * M + i[:, None]
            right_at = k[None, :] * M + j[:, None]
            left_slot = band * 16 * M + i
            right_slot = band * 16 * M + j
        else:
            unit: tl.constexpr = max(1, SIDE)
            left_slot = (i // unit * K + band * 16) // unit
            right_slot = (j // unit * K + band * 16) // unit
            offset = lanes // unit * unit * unit + lanes % unit
            left_at = (left_slot * unit * unit + i % unit * unit)[:, None] + offset[None, :]
            right_at = (right_slot * unit * unit + j % unit * unit)[:, None] + offset[None, :]
        left = tl.load(values + left_at, i[:, None] < M, 0)
        right = tl.load(values + tl.trans(right_at), j[None, :] < M, 0)
        same = tl.load(columns + left_slot, i < M, 0)[:, None] == tl.load(columns + right_slot, j < M, 0)[None, :]
        total += tl.where(same, tl.dot(left, right, input_precision="ieee", out_dtype=tl.float32), 0.0)
    live = (i[:, None] < M) & (j[None, :] < M)
    tl.store(out + i[:, None] * M + j[None, :], total, live)
    if p != q:
        tl.store(out + j[None, :] * M + i[:, None], total, live)


@triton.jit
def _half(x, out, M: tl.constexpr, K: tl.constexpr, TILE: tl.constexpr, STEP: tl.constexpr):
    """One tile of the lower half of X Xᵀ for a dense X."""
    p, q = tl.program_id(0), tl.program_id(1)
    if p < q:
        return
    i = p * TILE + tl.arange(0, TILE)
    j = q * TILE + tl.arange(0, TILE)
    total = tl.full((TILE, TILE), 0, tl.float32)
    for start in range(0, K, STEP):
        k = start + tl.arange(0, STEP)
        left = tl.load(x + i[:, None] * K + k[None, :], (i[:, None] < M) & (k[None, :] < K), 0)
        right = tl.load(x + tl.trans(j[:, None] * K + k[None, :]), (j[None, :] < M) & (k[:, None] < K), 0)
        total += tl.dot(left, right, input_precision="ieee", out_dtype=tl.float32)
    tl.store(out + i[:, None] * M + j[None, :], total, (i[:, None] < M) & (j[None, :] < M))


def half(x, out):
    rows, depth = x.shape
    grid = triton.cdiv(rows, 64)
    _half[(grid, grid)](x, out, rows, depth, 64, 32, num_warps=4)
    return out


def gram(packed, out):
    _, columns, values, rows, count, _, side = packed
    grid = triton.cdiv(rows, 64)
    _gram[(grid, grid)](columns, values, out, rows, count // rows, side, 64, num_warps=4)
    return out


@setup
@pytest.mark.usefixtures("cuda_device")
def check(data, bench):
    if data.structure == "symmetric":
        operand, product = dense(data, data.inputs[0], partial(hold, device="cuda")), half
        rows = len(operand)
    else:
        operand, product = common.pack(data, compressed), gram
        rows = operand[3]
    data.product_route = "triton_triangular_gram"
    common.charge(data)
    out = torch.empty((rows, rows), dtype=torch.float32, device="cuda")
    common.check(data, to_numpy(bench(product)(operand, out)))
