from functools import partial

from kbench import setup

import krn
from krn import Feature, Items, Vector, atomic, grid, items, kernel, math
from krn import types as T
from tests.bench.C3_grid_sync.common import THREADS
from tests.bench.common.py.block_operands import measure, place_inputs

ROWS = 16


@kernel
def word(value: T.fp) -> T.i32:
    return math.floor(value.to(T.f32)).to(T.i32) + 1


@kernel
def write_column(stored: Vector[T.i32], out: Vector[T.i32], lane: T.Integer, width: int) -> None:
    total = T.i32(0)
    for j in range(lane, stored.shape[0], width):
        total += stored[j]
    for i in range(lane, out.shape[0], width):
        out[i] = total


@kernel
def grid_sum[E: T.fp](
    x: Vector[E], stored: Vector[T.i32], totals: Vector[T.i32], out: Vector[T.i32], width: int
) -> None:
    """Each thread stores its word and the first `width` zero the totals. After the barrier each group of `width`
    threads sums `ROWS` rows, a position a thread, into the positions' totals; after the second every output reads
    its total."""
    start, stride = grid.thread_rank().to(T.i64), grid.num_threads().to(T.i64)
    chunks = (x.shape[0] + stride - 1) // stride
    for chunk in range(chunks):
        i = start + chunk * stride
        if i < x.shape[0]:
            stored[i] = word(x[i])
    if start < width:
        totals[start] = 0
    grid.sync()
    groups, lanes, column = (x.shape[0] + width * ROWS - 1) // (width * ROWS), max(stride // width, 1), start % width
    for turn in range((groups + lanes - 1) // lanes):
        group = start // width + turn * lanes
        if group < groups and start < lanes * width:
            total = T.i32(0)
            for row in range(ROWS):
                j = (group * ROWS + row) * width + column
                if j < x.shape[0]:
                    total += stored[j]
            atomic.add(totals, column, total)
    grid.sync()
    for chunk in range(chunks):
        i = start + chunk * stride
        if i < out.shape[0]:
            out[i] = totals[i % width]


@kernel
def publish[E: T.fp](x: Vector[E], stored: Vector[T.i32]) -> None:
    for i in items(stored):
        stored[i] = word(x[i])


@kernel
def read_columns(stored: Vector[T.i32], out: Vector[T.i32], width: int) -> None:
    for lane in items(min(width, out.shape[0])):
        write_column(stored, out, lane, width)


@setup
def check(data, bench, device):
    (x,), unpack = place_inputs(data, device)
    stored, out = (krn.empty(x.shape, dtype=T.i32, device=device) for _ in range(2))
    if device.target.has(Feature.GRID_SYNC):
        totals = krn.empty(THREADS, dtype=T.i32, device=device)
        measure(bench, unpack, grid_sum, x, stored, totals, out, THREADS, launch=Items(x.shape[0]))
    else:
        measure(bench, (*unpack, partial(publish, x, stored)), read_columns, stored, out, THREADS)
    data.check(out.numpy())
