"""The schedule of short lines: several lines a block in a register tile, each value read once and written once."""

import math as host_math
from collections.abc import Callable
from functools import lru_cache

from ... import Blocks, Const, Matrix, Tensor, block, kernel, math, struct
from ... import types as T
from ...runtime.factories import empty
from .constants import SHAPES_KEPT, TILE_DEFAULT, TILE_SHAPES

TILE_LIMIT = 8192  # the longest line a register tile holds


@struct
class Lines:
    """The register tile of short lines: its rows and its columns."""

    rows: Const[int]
    cols: Const[int]


@kernel
def tile_lines[E: T.fp](x: Matrix[E], y: Matrix[E], center, scale, lines: Lines) -> None:
    rows, cols = block.tile(lines.rows, lines.cols)
    values = x[rows, cols].to(T.f32)
    moved = values - center(values, axis=1, keepdims=True)
    y[rows, cols] = moved / scale(moved, axis=1, keepdims=True)


@kernel
def tile_weights[E: T.fp](x: Matrix[E], y: Matrix[E], weights, lines: Lines) -> None:
    rows, cols = block.tile(lines.rows, lines.cols)
    y[rows, cols] = weights(x[rows, cols].to(T.f32), axis=1)


@kernel
def tile_softmax[E: T.fp](x: Matrix[E], y: Matrix[E], lines: Lines) -> None:
    """The softmax of each line of the tile, whose lanes past a line read -inf, which weighs nothing.

    So no row has an empty maximum and the kernel has no failure to read back. A row past the last line reads only
    -inf, which the softmax takes to NaN, as it does a line of only -inf scores, and is never stored."""
    rows, cols = block.tile(lines.rows, lines.cols)
    y[rows, cols] = math.softmax(x[rows, cols].to(T.f32).pad[0, 0](-math.inf), axis=1)


def per_line[E: T.Scalar](
    source: Tensor[E],
    axes: int,
    short: Callable[[Tensor, Tensor, Lines, Blocks], None],
    long: Callable[[Tensor, Tensor], None],
) -> Tensor[E]:
    """The lines of `source` in a new tensor, written by `short` when a tile holds a line, else by `long`."""
    flat = len(source.shape) == 2 and axes == 1  # a matrix of lines already, which needs no view of its own
    lines = source if flat else source.reshape(-1, host_math.prod(source.shape[len(source.shape) - axes :]))
    out = empty(lines.shape, dtype=lines.dtype, device=lines.device)
    if lines.shape[1] <= TILE_LIMIT:
        limits = lines.device.adapter.limits.max_grid
        short(lines, out, *_tile(*lines.shape, lines.device.target.vendor, None if limits is None else limits[1]))
    else:
        long(lines, out)
    return out if flat else out.reshape(*source.shape)


@lru_cache(maxsize=SHAPES_KEPT)
def _tile(count: int, length: int, vendor: str, tall: int | None) -> tuple[Lines, Blocks]:
    """The tile of `count` lines of `length` values on a vendor's GPU, and its launch.

    Each shape's are kept, so a loop passes the same objects, which a launch matches by identity. `tall` is the most
    tiles of rows one launch takes along y, whose blocks the device may bound."""
    shape = TILE_SHAPES.get(vendor, TILE_DEFAULT)
    cols = 1 << (length - 1).bit_length()
    rows = max(1, shape.values // cols, -(-count // (count if tall is None else tall)))
    # no more threads than divide a line of a tile of several, since more replicate its values
    most = min(shape.most_shared, cols) if rows > 1 else 512
    threads = min(most, max(shape.fewest, rows * cols // shape.per_thread))
    return Lines(rows=rows, cols=cols), Blocks(1, -(-count // rows), threads=threads)
