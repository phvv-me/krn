import warnings
from collections.abc import Mapping
from functools import partial
from math import prod

from .. import Kernel, Matrix, Tensor, Tile, Vector, items, kernel, math
from .. import types as T
from ..compiler.dtypes import I32, Dtype, folded, from_sketch, to_sketch
from ..errors import PerformanceWarning
from ..facts.targets import Apple
from ..frontend.tensor import Reduction
from ..lang.apple import mpsgraph
from ..tracing import PACKAGE
from ..types.numbers.scalar import Ordered
from .candidates import Declined
from .general import General
from .held import held
from .routes import Work, tensor_seconds

ARGUMENTS = ("argmax", "argmin")


@kernel
def argmax_middle[E: Ordered](x: Tensor[E, T.L[3]], out: Tensor[T.i32, T.L[3]]) -> None:
    """The first position of each line's largest value, a thread a line: a NaN ranks above every number, so once a NaN
    is held it stays, and a tie keeps the earlier position."""
    for b, j in items(out.shape[0], out.shape[2]):
        best = x[b, 0, j]
        position = 0
        for r in range(1, x.shape[1]):
            value = x[b, r, j]
            if (best == best) & ((value != value) | (value > best)):
                best = value
                position = r
        out[b, 0, j] = position


@kernel
def argmin_middle[E: Ordered](x: Tensor[E, T.L[3]], out: Tensor[T.i32, T.L[3]]) -> None:
    """The first position of each line's smallest value, with the rule of `argmax_middle`."""
    for b, j in items(out.shape[0], out.shape[2]):
        best = x[b, 0, j]
        position = 0
        for r in range(1, x.shape[1]):
            value = x[b, r, j]
            if (best == best) & ((value != value) | (value < best)):
                best = value
                position = r
        out[b, 0, j] = position


@kernel
def fold_all[E: T.Scalar, R: T.Scalar](x: Vector[E], out: Vector[R], *, op: Kernel[..., R]) -> None:
    """`op` of every element of the vector: one declared reduction, which the compiler cuts into chunks."""
    out[0] = op(x[:])


@kernel
def fold_rows[E: T.Scalar, R: T.Scalar](x: Matrix[E], out: Vector[R], *, op: Kernel[..., R]) -> None:
    """`op` of each row. A row is contiguous, so the compiler gives a long one a block, or cuts it into chunks."""
    for r in items(out):
        out[r] = op(x[r, :])


@kernel
def fold_lines[E: T.Scalar, R: T.Scalar](x: Tensor[E, T.L[3]], out: Tensor[R, T.L[3]], *, op: Kernel[..., R]) -> None:
    """`op` of each line along the middle axis. A line strides through memory beside its neighbours', so many lines
    are a thread each."""
    for b, j in items(out.shape[0], out.shape[2]):
        out[b, 0, j] = op(x[b, :, j])


@kernel
def _sum[E: T.Scalar](line: Tile[E]):
    return line.sum(keepdims=False)


_WHOLE = {"sum": _sum, "mean": math.mean, "max": math.amax, "min": math.amin}
_POSITIONS = {"argmax": argmax_middle, "argmin": argmin_middle}


def axis_index(axis: int, rank: int) -> int:
    """The nonnegative index of an existing tensor axis."""
    if not -rank <= axis < rank:
        raise IndexError(f"axis {axis} is out of range for a tensor of rank {rank}")
    return axis % rank


@held
def reduce(source: Tensor, op: Reduction, axis: int | None, keepdims: bool) -> Tensor:
    """The `op` of a device tensor over `axis`, or over every axis when it is None, in a new tensor.

    The result is a device tensor of the operand's type, or of int32 for a sum of flags, which counts them. Each
    reduced axis stays at extent one with `keepdims` and is dropped without it."""
    element = from_sketch(source.dtype)
    if op == "mean" and element.is_int:
        raise TypeError(
            f"mean of {element} is refused: an integer tensor has no float mean, so convert the tensor to a float "
            "first, such as float32, and take the mean of that"
        )
    rank = len(source.shape)
    if not 1 <= rank <= 3:
        raise TypeError(f"reduce takes a tensor of rank 1 to 3, and this tensor has rank {rank}")
    if axis is not None:
        axis = axis_index(axis, rank)
    if op in ARGUMENTS:
        return _arg(source, op, axis, keepdims)
    result = folded(element)[1] if op == "sum" else element
    if axis is None or rank == 1:
        out = source.device._empty(to_sketch(result), 1)
        fold_all(_flat(source), out, op=_WHOLE[op])
        return out._reshape((1,) * rank if keepdims else ())
    return along(source, op, axis, keepdims=keepdims, out=result)


def _dense(source: Tensor) -> bool:
    """Whether the elements of `source` lie row-major in memory, so its last axis is contiguous."""
    return source.view.element_strides == tuple(prod(source.shape[axis + 1 :]) for axis in range(len(source.shape)))


def _flat(source: Tensor) -> Tensor:
    """`source` as one vector of its elements: the view itself when its elements are row-major, else a dense copy, which
    warns with its bytes (CONTRIBUTING rule 48: nothing is copied silently)."""
    count = prod(source.shape)
    if _dense(source):
        return source._reshape((count,))
    element = from_sketch(source.dtype)
    warnings.warn(
        f"the reduction copies {count} {element} elements ({count * element.bits // 8} bytes) of a view of shape "
        f"{source.shape}, since its elements are not row-major, so one fold cannot read them in place",
        PerformanceWarning,
        skip_file_prefixes=(PACKAGE,),
    )
    return source.copy()._reshape((count,))


def _arg(source: Tensor, op: Reduction, axis: int | None, keepdims: bool) -> Tensor:
    """The int32 position of each row's extremum over `axis`, which NumPy's argmax and argmin give. With no axis the
    tensor is read flat, so the result is one position, as NumPy reads it."""
    rank = len(source.shape)
    if axis is None:
        count = 1
        for extent in source.shape:
            count *= extent
        found = along(source._reshape((count,)), op, 0, keepdims=False, out=I32)
        return found._reshape((1,) * rank) if keepdims else found
    return along(source, op, axis, keepdims=keepdims, out=I32)


def _fold_costs(source: Tensor, op: Reduction, axis: int, *, keepdims: bool, out: Dtype) -> Mapping[str, float]:
    """The seconds of each measured body of a fold along one axis."""
    return tensor_seconds(source, "along", Work.lines(source, axis))


@partial(General, costs=_fold_costs)
def along(source: Tensor, op: Reduction, axis: int, *, keepdims: bool, out: Dtype) -> Tensor:
    """`source` reduced over one axis, in the type `out`.

    The axis is moved to the middle of a rank-3 view for the kernel (`_lines`). Where the reduced axis goes, the result
    is made in its own shape and the kernel's views of it and of the source are its launch's alone, which a held call's
    replay does not make (`krn.ops.held`).
    """
    rank = len(source.shape)
    shape = tuple(1 if a == axis else extent for a, extent in enumerate(source.shape) if keepdims or a != axis)
    if op not in ARGUMENTS and axis == rank - 1 and _dense(source):
        rows = prod(source.shape[:-1])
        folded = source.device._empty(to_sketch(out), *shape)
        dense = source if rank == 2 else source._reshape((rows, source.shape[-1]))
        fold_rows(dense, folded if shape == (rows,) else folded._reshape((rows,)), op=_WHOLE[op])
        return folded
    lines, order = _lines(source, axis)
    outer, _, inner = lines.shape
    if op not in ARGUMENTS and not keepdims:
        folded = source.device._empty(to_sketch(out), *shape)
        fold_lines(lines, folded._reshape((outer, 1, inner)), op=_WHOLE[op])
        return folded
    result = source.device._empty(to_sketch(out), outer, 1, inner)
    if op in ARGUMENTS:
        _POSITIONS[op](lines, result)
    else:
        fold_lines(lines, result, op=_WHOLE[op])
    if not keepdims:
        return result._reshape(tuple(source.shape[a] for a in order if a != axis))
    permuted = tuple(1 if a == axis else source.shape[a] for a in order)
    return result._reshape(permuted).transpose(*(order.index(a) for a in range(rank)))


def _lines(source: Tensor, axis: int) -> tuple[Tensor, list[int]]:
    """The rank-3 (outer, n, inner) view of `source` with `axis` in the middle, and the order of its axes."""
    rank = len(source.shape)
    kept = [a for a in range(rank) if a != axis]
    order = [*kept[:1], axis, *kept[1:]]
    view = source if order == list(range(rank)) else source.transpose(*order)
    lifted = {1: (1, *view.shape, 1), 2: (*view.shape, 1), 3: view.shape}[rank]
    return (view if lifted == view.shape else view._reshape(lifted)), order


@along.on(Apple, library=True)
def mpsgraph_fold(source: Tensor, op: Reduction, axis: int, *, keepdims: bool, out: Dtype) -> Tensor:
    """MPSGraph's reduction over the tensor's buffer.

    A position is krn's own, since the graph breaks ties its way."""
    if op in ARGUMENTS or not mpsgraph.takes(source):
        raise Declined("MPSGraph folds dense float32 or float16 tensors at the start of their buffers")
    shape = tuple(1 if a == axis else extent for a, extent in enumerate(source.shape))
    found = source.device._empty(to_sketch(out), *shape)
    mpsgraph.reduce(source, found, op, axis, source.device.launch_stream())
    return found if keepdims else found._reshape(tuple(extent for a, extent in enumerate(source.shape) if a != axis))
