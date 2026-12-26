"""Gather one logical row directly from compressed buffers."""

import triton
import triton.language as tl
from kbench.marker import preparation

from tests.bench.common.py.torch_rows import compressed


@preparation
def packed(data, matrix):
    pointers, columns, values, rows, count, size, side = compressed(data, matrix)
    data.product_route = "triton_row"
    return pointers, columns, values, rows, count, triton.next_power_of_2(max(size, 1)), side


@triton.jit
def first(pointers, row, COUNT: tl.constexpr, SIDE: tl.constexpr):
    """Where the entries of `row` start among coordinates sorted by row; zero for a layout that needs no search."""
    lower = 0
    if SIDE == 0:
        upper = COUNT
        while lower < upper:
            mid = lower + (upper - lower) // 2
            before = tl.load(pointers + mid) < row
            lower = tl.where(before, mid + 1, lower)
            upper = tl.where(before, upper, mid)
    return lower


@triton.jit
def gather_at(pointers, columns, values, row, base, offset, M: tl.constexpr, COUNT: tl.constexpr, SIDE: tl.constexpr):
    """The entries of `row` at the slots `offset`, `base` being what `first` returned for the row.

    Each size is its own parameter: Triton 3.9 keeps a value unpacked from a tuple out of `tl.arange` and of the
    branches it resolves while compiling."""
    if SIDE == -1:
        slot = offset * M + row
        valid = slot < COUNT
        col = tl.load(columns + slot, valid, 0)
    elif SIDE == 0:
        slot = base + offset
        valid = (slot < COUNT) & (tl.load(pointers + slot, slot < COUNT, 0) == row)
        col = tl.load(columns + slot, valid, 0)
    else:
        tile = tl.load(pointers + row // SIDE).to(tl.int32) + offset // SIDE
        valid = tile < tl.load(pointers + row // SIDE + 1)
        col = tl.load(columns + tile, valid, 0) * SIDE + offset % SIDE
        slot = (tile * SIDE + row % SIDE) * SIDE + offset % SIDE
    weight = tl.load(values + slot, valid, 0.0)
    return col.to(tl.int32), weight, valid


@triton.jit
def gather(
    pointers, columns, values, row, M: tl.constexpr, COUNT: tl.constexpr, SLOTS: tl.constexpr, SIDE: tl.constexpr
):
    base = first(pointers, row, COUNT, SIDE)
    return gather_at(pointers, columns, values, row, base, tl.arange(0, SLOTS), M, COUNT, SIDE)
