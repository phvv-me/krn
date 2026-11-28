"""The three line functions: `normalize`, `softmax` and `log_softmax`."""

from ... import Tensor, math
from ... import types as T
from . import chunks
from .defaults import origin, unit
from .forms import Statistic, chunk_forms
from .tile import per_line, tile_lines, tile_softmax, tile_weights


def normalize[E: T.Scalar](
    source: Tensor[E], axes: int = 1, *, center: Statistic = origin, scale: Statistic = unit
) -> Tensor[E]:
    """`(x - center) / scale` on each line of a device float tensor, in a new tensor.

    axes: the trailing axes that make a line.
    center: a reduction of the line, `origin` (none) by default; a line longer than `TILE_LIMIT` takes one of `CENTERS`.
    scale: a reduction of the moved line, `unit` (none) by default; a long line takes one of `SCALES`."""
    return per_line(
        source,
        axes,
        lambda lines, out, shape, launch: tile_lines(lines, out, center, scale, shape, launch=launch),
        lambda lines, out: chunks.affine(lines, out, *chunk_forms(center, scale)),
    )


def softmax[E: T.Scalar](source: Tensor[E], axes: int = 1) -> Tensor[E]:
    """`math.softmax` of each line of the `axes` trailing axes of a device float tensor, in a new tensor."""
    return per_line(
        source,
        axes,
        lambda lines, out, shape, launch: tile_softmax(lines, out, shape, launch=launch),
        lambda lines, out: chunks.softmax(lines, out),
    )


def log_softmax[E: T.Scalar](source: Tensor[E], axes: int = 1) -> Tensor[E]:
    """`math.log_softmax` of each line of the trailing `axes` of a device float tensor, in a new tensor."""
    return per_line(
        source,
        axes,
        lambda lines, out, shape, launch: tile_weights(lines, out, math.log_softmax, shape, launch=launch),
        lambda lines, out: chunks.log_softmax(lines, out),
    )
