from collections.abc import Sequence
from itertools import groupby
from math import prod

from ... import Tensor, items, kernel, math
from ... import types as T
from ...lib.held import held
from ...lib.tensor_reduce import axis_index
from ...runtime.factories import empty
from . import chunks
from .defaults import origin, unit
from .forms import Statistic, chunk_forms
from .tile import per_line, tile_lines, tile_softmax, tile_weights


@kernel
def middle_lines[E: T.fp](x: Tensor[E, T.L[3]], y: Tensor[E, T.L[3]], center, scale) -> None:
    """Each line along the middle axis of `x`, moved by its `center` twice and divided by its `scale`.

    The second center is `tile_lines`'s: it takes back the offset a float32 mean rounds away."""
    for o, i in items(x.shape[0], x.shape[2]):
        moved = x[o, :, i].to(T.f32)
        moved = moved - center(moved, axis=0, keepdims=False)
        moved = moved - center(moved, axis=0, keepdims=False)
        y[o, :, i] = moved / scale(moved, axis=0, keepdims=False)


@held
def normalize[E: T.Scalar](
    source: Tensor[E], axes: int | Sequence[int] = 1, *, center: Statistic = origin, scale: Statistic = unit
) -> Tensor[E]:
    """`(x - center) / scale` on each line of a device float tensor, in a new tensor.

    axes: the axes that make a line, or how many trailing axes do. Axes that are not the trailing ones are one run
        (features between the batch and the positions) or the two runs around one kept run (batch normalization).
    center: a reduction of the line, `origin` (none) by default; a line longer than a tile holds, or one of two runs
        of axes, takes one of `CENTERS`.
    scale: a reduction of the moved line, `unit` (none) by default; such a line takes one of `SCALES`."""
    rank = len(source.shape)
    if isinstance(axes, int):
        if not 1 <= axes <= rank:
            raise ValueError(f"normalize needs between 1 and {rank} trailing axes, got {axes}")
        chosen = set(range(rank - axes, rank))
    else:
        chosen = {axis_index(axis, rank) for axis in axes}
        if not chosen or len(chosen) != len(axes):
            raise ValueError("normalize needs at least one axis and each axis must be distinct")
    if 0 in source.shape:
        return empty(source.shape, dtype=source.dtype, device=source.device)
    runs = [
        (inside, prod(source.shape[axis] for axis in run)) for inside, run in groupby(range(rank), chosen.__contains__)
    ]
    match [inside for inside, _ in runs]:
        case [True] | [False, True]:
            return per_line(
                source,
                len(chosen),
                lambda lines, out, shape, launch: tile_lines(lines, out, center, scale, shape, launch=launch),
                lambda lines, out: chunks.affine(lines, out, *chunk_forms(center, scale)),
            )
        case [True, False] | [False, True, False]:
            view = source.reshape(*([1] * (3 - len(runs))), *(extent for _, extent in runs))
            result = source.device._empty(source.dtype, *source.shape)
            middle_lines(view, result._reshape(view.shape), center, scale)
        case [True, False, True]:
            (_, across), _, (_, span) = runs
            view = source.reshape(-1, span)
            result = source.device._empty(source.dtype, *source.shape)
            chunks.affine(view, result._reshape(view.shape), *chunk_forms(center, scale), across=across)
        case _:
            raise ValueError(
                f"`normalize` takes lines along one run of axes, or along the two runs around one kept run, not along "
                f"axes {sorted(chosen)} of {rank}: make the tensor with the axes of a line adjacent"
            )
    return result  # the views of the source and the result only launches take, which a held call's replay does not make


@held
def softmax[E: T.Scalar](source: Tensor[E], axes: int = 1) -> Tensor[E]:
    """`math.softmax` of each line of the `axes` trailing axes of a device float tensor, in a new tensor."""
    return per_line(
        source,
        axes,
        lambda lines, out, shape, launch: tile_softmax(lines, out, shape, launch=launch),
        lambda lines, out: chunks.softmax(lines, out),
    )


@held
def log_softmax[E: T.Scalar](source: Tensor[E], axes: int = 1) -> Tensor[E]:
    """`math.log_softmax` of each line of the trailing `axes` of a device float tensor, in a new tensor."""
    return per_line(
        source,
        axes,
        lambda lines, out, shape, launch: tile_weights(lines, out, math.log_softmax, shape, launch=launch),
        lambda lines, out: chunks.log_softmax(lines, out),
    )
