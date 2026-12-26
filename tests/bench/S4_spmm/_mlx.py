"""Multiply packed rows with MLX, gathering right-hand tiles on every call. MLX stores neither the pairs of a 2:4
matrix nor one half of a symmetric one, so it multiplies those two as dense matrices."""

import mlx.core as mx
from kbench import setup
from kbench.mlx import hold, to_numpy

from tests.bench.common.py.dense_operand import dense
from tests.bench.common.py.mlx_rows import compressed
from tests.bench.common.py.packed_rows import check_output
from tests.bench.common.py.product_groups import batch_width, pack

from . import common


def product(columns, values, right, plan):
    rows, side, batch, height, lengths = plan
    unit = max(side, 1)
    width = right.shape[1]
    if side == -1:
        columns = columns.reshape(-1, rows).T
        values = values.reshape(-1, rows).T
    indices = columns.reshape(batch, -1)
    tiles = values.reshape(batch, -1, unit, unit)
    blocks = right.reshape(-1, unit, width)
    start, parts = 0, []
    for size in lengths:
        stop = start + height * size
        if size:
            left = tiles[:, start:stop].reshape(batch, height, size, unit, unit)
            left = left.transpose(0, 1, 3, 2, 4).reshape(batch, height * unit, size * unit)
            index = indices[:, start : start + size]
            rhs = mx.take(blocks, index, axis=0).reshape(batch, size * unit, width)
            parts.append(left @ rhs)
        else:
            parts.append(mx.zeros((batch, height * unit, width), dtype=right.dtype))
        start = stop
    return (parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)).reshape(rows, width)


def multiply(buffers, right, plan):
    """Limit live gathers when independent rows or wide outputs need large temporaries."""
    pointers, columns, values = buffers
    rows, side, batch, _, lengths = plan
    if size := batch_width(plan):
        position = pointers[:-1, None] + mx.arange(size, dtype=mx.uint32)
        live = position < pointers[1:, None]
        index = mx.where(live, position, mx.zeros_like(position))
        columns = mx.take(columns, index, axis=0)
        tiles = mx.take(values.reshape(-1, side, side), index, axis=0)
        values = mx.where(live[:, :, None, None], tiles, mx.zeros_like(tiles))
        batch, lengths = rows // side, (size,)
        plan = rows, side, batch, 1, lengths
    gathered = batch * sum(lengths) * max(1, side) * right.itemsize
    stripe = max(1, (256 << 20) // max(gathered, 1))
    if right.shape[1] <= stripe:
        result = product(columns, values, right, plan)
    else:
        parts = []
        for start in range(0, right.shape[1], stripe):
            part = product(columns, values, right[:, start : start + stripe], plan)
            mx.eval(part)
            parts.append(part)
        result = mx.concatenate(parts, axis=1)
    mx.async_eval(result)
    return result


def whole(left, right):
    result = left @ right
    mx.async_eval(result)
    return result


@setup
def check(data, bench):
    a, b = data.inputs
    right = hold(b)
    mx.eval(right)
    if data.structure in ("nm", "symmetric"):
        left = dense(data, a, hold)
        mx.eval(left)
        data.product_route = "mlx_dense_matmul"
        common.charge(data)
        check_output(data, to_numpy(bench(whole)(left, right)))
        return
    buffers, plan = pack(data, a, compressed, "mlx_gather_matmul")
    common.charge(data)
    check_output(data, to_numpy(bench(multiply)(buffers, right, plan)))
