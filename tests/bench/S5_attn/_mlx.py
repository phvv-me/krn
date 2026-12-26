"""Run native MLX attention over keys gathered from the measured sparse layout."""

from time import perf_counter_ns

import mlx.core as mx
from kbench import setup
from kbench.marker import preparation
from kbench.mlx import hold, to_numpy
from packed_rows import check_output

from tests.bench.common.py.grouping import groups
from tests.bench.common.py.mlx_rows import compressed

from . import common


@preparation
def pack(data, support):
    pattern = compressed(data, support)
    start = perf_counter_ns()
    height, lengths = groups(support)
    data.pack_ns += perf_counter_ns() - start
    data.product_route = "mlx_sdpa_f32"
    return pattern, height, lengths, data.params.get("window", 0)


def indices(pattern, nnz):
    """Recover live columns in query order, including padded ELL and partial BSR blocks."""
    pointers, columns, values, rows, count, size, side = pattern
    if side == -1:
        keys = columns.reshape(size, rows).T.flatten()
        if count != nnz:
            dead = values.reshape(size, rows).T.flatten() == 0
            slots = mx.arange(count)
            live = mx.sort(mx.where(dead, count, slots))[:nnz]
            keys = mx.take(keys, live)
        return keys, 1
    if count == nnz:
        return columns, max(1, side)
    slots = mx.arange(count)
    tile = slots // (side * side)
    block = mx.searchsorted(pointers[1:], tile, side="right")
    row = block * side + (slots // side) % side
    key = mx.take(columns, tile) * side + slots % side
    order = mx.argsort(mx.where(values.flatten() == 0, rows * count, row * count + slots))
    return mx.take(key, order[:nnz]), 1


def gather(tensor, index, unit):
    width = tensor.shape[-1]
    blocks = tensor.reshape(-1, unit, width)
    return mx.take(blocks, index, axis=0).reshape(index.shape[0], 1, -1, width)


def window_bias(index, unit, window, height, group):
    offset, period = group
    start = (mx.arange(index.shape[0]) * period + offset) * height
    row = start[:, None] + mx.arange(height)
    keys = index.astype(mx.int32)[:, :, None] * unit + mx.arange(unit)
    column = keys.reshape(index.shape[0], 1, -1)
    distance = row[:, :, None] - column
    keep = (distance >= 0) & ((distance < window) | (column < 4))
    return mx.where(keep, -distance.astype(mx.float32) / window, -mx.inf)[:, None]


def attend(q, k, v, plan):
    pattern, height, lengths, window = plan
    batch = len(q) // (height * len(lengths))
    keys, unit = indices(pattern, batch * height * sum(lengths))
    columns = keys.reshape(batch, -1)
    queries = q.astype(mx.float32).reshape(batch, 1, -1, q.shape[-1])
    k, v = k.astype(mx.float32), v.astype(mx.float32)
    scale = q.shape[-1] ** -0.5 * (0.5 if window else 1.0)
    parts, start = [], 0
    for i, length in enumerate(lengths):
        index = columns[:, start : start + length // unit]
        start += (height // unit) * (length // unit)
        query = queries[:, :, i * height : (i + 1) * height]
        if not length:
            parts.append(mx.zeros_like(query))
            continue
        bias = window_bias(index, unit, window, height, (i, len(lengths))) if window else None
        out = mx.fast.scaled_dot_product_attention(
            query, gather(k, index, unit), gather(v, index, unit), scale=scale, mask=bias
        )
        if bias is not None:
            out = mx.where(mx.any(mx.isfinite(bias), axis=-1, keepdims=True), out, 0.0)
        parts.append(out)
    result = (parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=2)).reshape(q.shape)
    result = result.astype(q.dtype)
    mx.async_eval(result)
    return result


@setup
def check(data, bench):
    support, q, k, v = data.inputs
    plan = pack(data, support)
    inputs = tuple(map(hold, (q, k, v)))
    mx.eval(*inputs)
    common.charge(data)
    check_output(data, to_numpy(bench(attend)(*inputs, plan)))
