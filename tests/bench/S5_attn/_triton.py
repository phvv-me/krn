import pytest
import torch
import triton
import triton.language as tl
from kbench import setup
from kbench.tensors import hold, to_numpy

from tests.bench.common.py.packed_rows import check_output
from tests.bench.common.py.triton_rows import gather, packed

from . import common


@triton.jit
def _attend(
    pointers,
    columns,
    values,
    q,
    k,
    v,
    out,
    M: tl.constexpr,
    COUNT: tl.constexpr,
    SLOTS: tl.constexpr,
    SIDE: tl.constexpr,
    D: tl.constexpr,
    WIDTH: tl.constexpr,
    WINDOW: tl.constexpr = 0,
):
    row = tl.program_id(0)
    col, weight, valid = gather(pointers, columns, values, row, M, COUNT, SLOTS, SIDE)
    valid = valid & (weight != 0)
    if WINDOW:
        distance = row - col.to(tl.int32)
        valid = valid & (distance >= 0) & ((col < 4) | (distance < WINDOW))
    dot = tl.full((SLOTS,), 0.0, tl.float32)
    for start in range(0, D, WIDTH):
        feature = start + tl.arange(0, WIDTH)
        index = col[:, None] * D + feature[None, :]
        mask = valid[:, None] & (feature[None, :] < D)
        query = tl.load(q + row * D + feature, feature < D, 0.0)
        keys = tl.load(k + index, mask, 0.0)
        dot += tl.sum(keys.to(tl.float32) * query[None, :].to(tl.float32), axis=1)
    score = dot * (D**-0.5)
    if WINDOW:
        score = score * 0.5 - distance.to(tl.float32) / WINDOW
    peak = tl.max(tl.where(valid, score, -3.4028234663852886e38), axis=0)
    mass = tl.exp(tl.where(valid, score - peak, -float("inf")))
    total = tl.sum(mass, axis=0)
    prob = mass / tl.where(total > 0, total, 1.0)
    for start in range(0, D, WIDTH):
        feature = start + tl.arange(0, WIDTH)
        index = col[:, None] * D + feature[None, :]
        mask = valid[:, None] & (feature[None, :] < D)
        result = tl.sum(tl.load(v + index, mask, 0.0) * prob[:, None], axis=0)
        tl.store(out + row * D + feature, result, feature < D)


def attend(tensors, out, pattern, window):
    q, k, v = tensors
    pointers, columns, values, m, count, slots, side = pattern
    d = q.shape[1]
    width = triton.next_power_of_2(d) if d <= 128 else 32
    if slots >= 256:
        width = min(width, 16 if slots >= 512 else 64)
    _attend[(m,)](
        pointers,
        columns,
        values,
        q,
        k,
        v,
        out,
        m,
        count,
        slots,
        side,
        d,
        width,
        window,
        num_warps=1 if slots <= 32 else 4,
    )
    return out


@setup
@pytest.mark.usefixtures("cuda_device")
def check(data, bench):
    support, q, k, v = data.inputs
    pattern = packed(data, support)
    inputs = [hold(x, "cuda") for x in (q, k, v)]
    window = common.charge(data)
    out = torch.empty_like(inputs[0])
    check_output(data, to_numpy(bench(attend)(inputs, out, pattern, window)))
