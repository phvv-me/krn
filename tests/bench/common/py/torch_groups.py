"""Gather packed masks in groups of queries sharing the same live keys."""

from time import perf_counter_ns

import torch
from kbench.marker import preparation

from tests.bench.common.py.grouping import groups
from tests.bench.common.py.torch_rows import compressed


@preparation
def pack(data, support, route):
    pattern = compressed(data, support)
    start = perf_counter_ns()
    height, lengths = groups(support)
    data.pack_ns += perf_counter_ns() - start
    data.product_route = route
    return pattern, height, lengths, data.params.get("window", 0)


def partial_tiles(pointers, columns, values, side, nnz):
    """Restore row order after removing holes within BSR tiles."""
    slot = torch.nonzero_static(values, size=nnz).flatten()
    tile = slot // (side * side)
    block = torch.searchsorted(pointers.view(torch.int32)[1:], tile.int(), right=True)
    row = block * side + (slot // side) % side
    key = columns.index_select(0, tile) * side + slot % side
    return key.index_select(0, row.argsort(stable=True))


def indices(pattern, nnz):
    pointers, columns, values, rows, count, size, side = pattern
    columns = columns.view(torch.int32)
    if side == -1:
        keys = columns.view(size, rows).T.reshape(-1)
        if count != nnz:
            live = values.view(size, rows).T.reshape(-1)
            keys = keys.index_select(0, torch.nonzero_static(live, size=nnz).flatten())
        return keys, 1
    if count != nnz:
        return partial_tiles(pointers, columns, values, side, nnz), 1
    return columns, max(1, side)


def gather(tensor, index, unit, batch, length):
    width = tensor.shape[-1]
    blocks = tensor.view(-1, unit, width)
    return blocks.index_select(0, index).view(batch, 1, length, width)


def grouped(q, k, v, plan, scale, stripe):
    pattern, height, lengths, window = plan
    if window:
        scale *= 0.5
    batch = len(q) // (height * len(lengths))
    keys, unit = indices(pattern, batch * height * sum(lengths))
    columns = keys.view(batch, -1)
    queries = q.view(batch, 1, -1, q.shape[-1])
    parts, start = [], 0
    for i, length in enumerate(lengths):
        index = columns[:, start : start + length // unit].reshape(-1)
        start += (height // unit) * (length // unit)
        query = queries[:, :, i * height : (i + 1) * height]
        layout = (unit, length, window, (i, len(lengths)))
        parts.append(stripe(query, (k, v), index, layout, scale))
    return (parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)).reshape_as(q)
