from dataclasses import replace

import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

from tests.bench.common.py.packed_rows import check_output
from tests.bench.common.py.triton_rows import first, gather_at, packed


@triton.jit
def _rows(
    pointers,
    columns,
    values,
    b,
    out,
    M: tl.constexpr,
    COUNT: tl.constexpr,
    SLOTS: tl.constexpr,
    SIDE: tl.constexpr,
    N: tl.constexpr,
    WIDTH: tl.constexpr,
    CHUNK: tl.constexpr,
):
    row = tl.program_id(0)
    feature = tl.program_id(1) * WIDTH + tl.arange(0, WIDTH)
    base = first(pointers, row, COUNT, SIDE)
    total = tl.zeros((WIDTH,), tl.float32)
    for start in range(0, SLOTS, CHUNK):
        offset = start + tl.arange(0, CHUNK)
        col, weight, valid = gather_at(pointers, columns, values, row, base, offset, M, COUNT, SIDE)
        product = tl.load(b + col[:, None] * N + feature[None, :], valid[:, None] & (feature[None, :] < N), 0.0)
        total += tl.sum(product.to(tl.float32) * weight[:, None].to(tl.float32), axis=0)
    tl.store(out + row * N + feature, total, feature < N)


@triton.jit
def _tiles(pointers, columns, values, b, out, SIDE: tl.constexpr, N: tl.constexpr, WIDTH: tl.constexpr):
    group = tl.program_id(0)
    feature = tl.program_id(1) * WIDTH + tl.arange(0, WIDTH)
    inner = tl.arange(0, SIDE)
    total = tl.zeros((SIDE, WIDTH), tl.float32)
    for tile in range(tl.load(pointers + group).to(tl.int32), tl.load(pointers + group + 1).to(tl.int32)):
        block = tl.load(values + (tile * SIDE + inner[:, None]) * SIDE + inner[None, :])
        col = tl.load(columns + tile).to(tl.int32) * SIDE + inner
        right = tl.load(b + col[:, None] * N + feature[None, :], feature[None, :] < N, 0.0)
        if SIDE >= 16:
            total += tl.dot(block, right, input_precision="ieee", out_dtype=tl.float32)
        else:
            total += tl.sum(block[:, :, None].to(tl.float32) * right[None, :, :].to(tl.float32), axis=1)
    tl.store(out + (group * SIDE + inner)[:, None] * N + feature[None, :], total, feature[None, :] < N)


def multiply(a, b, out):
    pointers, columns, values, m, count, slots, side = a
    n = b.shape[1]
    if side >= 4:
        _tiles[(m // side, triton.cdiv(n, 64))](pointers, columns, values, b, out, side, n, 64, num_warps=1)
    else:
        width = min(128, max(32, triton.next_power_of_2(n)))
        _rows[(m, triton.cdiv(n, width))](
            pointers, columns, values, b, out, m, count, slots, side, n, width, min(16, slots), num_warps=1
        )
    return out


@setup
@pytest.mark.usefixtures("cuda_device")
def check(data, bench):
    left, right = data.inputs
    a = packed(data, left)
    if a[-1] >= 4:
        data.product_route = "triton_tile"
    b = hold(right, "cuda")
    data.work = replace(
        data.work, bytes=data.storage_bytes + right.nbytes + left.shape[0] * right.shape[1] * right.itemsize
    )
    out = torch.empty((left.shape[0], right.shape[1]), device=b.device, dtype=b.dtype)
    check_output(data, to_numpy(bench(multiply)(a, b, out)))
