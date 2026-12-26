import math as host_math
from collections.abc import Callable
from functools import lru_cache

from ... import Blocks, Kernel, Matrix, Tensor, Tile, block, kernel, math, struct
from ... import types as T
from ...runtime.factories import empty
from .constants import LINES_ALONE, LINES_SHARED, SHAPES_KEPT, TILE_DEFAULT, TILE_SHAPES
from .shapes import TileShape


@struct
class Lines:
    """The register tile of short lines: its rows, a block's along x, and its columns, every line's from its first
    value, so a valid line holds its first value and a reduction over it raises nothing on the device."""

    rows: int
    cols: int


@kernel
def tile_lines[E: T.fp](
    x: Matrix[E], y: Matrix[E], center: Kernel[..., Tile[T.f32]], scale: Kernel[..., Tile[T.f32]], lines: Lines
) -> None:
    """Each line of the tile moved by its `center` twice and divided by its `scale`.

    The second center takes back what the first rounded away: a float32 mean of a line far from zero holds the line's
    offset only to half its ulp, which moves every value of a line at 100,000 by up to 0.004."""
    rows = block.tile(lines.rows)
    values = x[rows, : lines.cols].to(T.f32)
    shifted = values - center(values, axis=1, keepdims=True)
    moved = shifted - center(shifted, axis=1, keepdims=True)
    y[rows, : lines.cols] = moved / scale(moved, axis=1, keepdims=True)


@kernel
def tile_weights[E: T.fp](x: Matrix[E], y: Matrix[E], weights: Kernel[..., Tile[T.f32]], lines: Lines) -> None:
    """`weights` of each line of the tile, whose lanes past a line read -inf, the score that weighs nothing."""
    rows = block.tile(lines.rows)
    y[rows, : lines.cols] = weights(x[rows, : lines.cols].to(T.f32).pad[0, 0](-math.inf), axis=1)


def per_line[E: T.Scalar](
    source: Tensor[E],
    axes: int,
    short: Callable[[Tensor, Tensor, Lines, Blocks], None],
    long: Callable[[Tensor, Tensor], None],
) -> Tensor[E]:
    """The lines of `source` in a new tensor of its shape.
    `short` writes them when a tile holds a line, else `long`. Each writes into the result viewed as lines: a view
    only launches take, which a held call's replay does not make."""
    if 0 in source.shape:
        return empty(source.shape, dtype=source.dtype, device=source.device)
    flat = len(source.shape) == 2 and axes == 1
    lines = source if flat else source.reshape(-1, host_math.prod(source.shape[len(source.shape) - axes :]))
    result = source.device._empty(source.dtype, *source.shape)
    out = result if flat else result._reshape(lines.shape)
    if _extent(lines.shape[1], shape := TILE_SHAPES.get(lines.device.target.vendor, TILE_DEFAULT)) <= shape.widest:
        limits = lines.device.adapter.limits.max_grid
        short(lines, out, *_tile(*lines.shape, lines.device.target.vendor, None if limits is None else limits[0]))
    else:
        long(lines, out)
    return result


@lru_cache(maxsize=SHAPES_KEPT)
def _tile(count: int, length: int, vendor: str, most_blocks: int | None) -> tuple[Lines, Blocks]:
    """The tile of `count` lines of `length` values, and its launch of at most `most_blocks` blocks.

    Up to `LINES_ALONE` lines have a block each, and more of them share a tile of at most `LINES_SHARED`. Those shapes
    were the fastest on the M4 Pro, the M5 Ultra and Thor."""
    shape = TILE_SHAPES.get(vendor, TILE_DEFAULT)
    cols = _extent(length, shape)
    shared = 1 if count <= LINES_ALONE else min(shape.values // cols, LINES_SHARED)
    rows = max(1, shared, -(-count // (count if most_blocks is None else most_blocks)))
    threads = min(shape.most, max(shape.fewest, rows * cols // shape.per_thread))
    return Lines(rows=rows, cols=cols), Blocks(-(-count // rows), threads=threads)


def _extent(length: int, shape: TileShape) -> int:
    """The columns of a tile that holds lines of `length`.

    The power of two that covers them up to `shape.longest`, and past it the multiple of `shape.step` that does, which
    pads a line by less."""
    power = 1 << (length - 1).bit_length()
    return power if power <= shape.longest else -(-length // shape.step) * shape.step
