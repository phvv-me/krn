"""The host reductions of a device tensor: `sum`, `max`, `min` and `mean` over one axis, or over every axis.

Each op is a library kernel over the middle axis of a rank-3 view (outer, n, inner): a block owns one outer row and
64 inner columns, and a pipelined loop folds 64-row tiles of the reduced axis into a (1, 64) accumulator. The host
moves the reduced axis to the middle with a transpose, and adds or drops extents of one with size-one views, so no
bytes move. A reduction over every axis runs one axis at a time. Ragged extents need no masking: a tile reduction
skips invalid lanes and a store leaves them alone.

The fold runs in its working type: f32 for a sum or mean of a float of at most 32 bits, the operand's type otherwise,
so a float64 sums in f64 and an integer wraps in its own type. A partial keeps the working type between the axes of an
every-axis reduction, and one cast converts the result to the operand's type. A max or min is exact in the operand type.
"""

from krn import Tensor, Tiles, block, kernel, math, pipelined, zeros
from krn import types as T
from krn.compiler.dtypes import F32, I32, Dtype, from_sketch, to_sketch
from krn.types.numbers.scalar import Ordered

from ..frontend.tensor import Reduction

ARGUMENTS = ("argmax", "argmin")


@kernel
def sum_middle[E: T.Scalar, A: T.Scalar](x: Tensor[E, T.L[3]], partial: Tensor[A, T.L[3]]) -> None:
    b, cols = block.index().y, block.tile(64)
    total = zeros(partial.dtype, 1, 64)
    for r in pipelined(x.shape[1], 64):
        total += x[b, r, cols].sum(axis=0, keepdims=True, D=partial.dtype)
    partial[b, 0:1, cols] = total


@kernel
def mean_middle[E: T.Scalar, A: T.Scalar](x: Tensor[E, T.L[3]], partial: Tensor[A, T.L[3]]) -> None:
    b, cols = block.index().y, block.tile(64)
    total = zeros(partial.dtype, 1, 64)
    for r in pipelined(x.shape[1], 64):
        total += x[b, r, cols].sum(axis=0, keepdims=True, D=partial.dtype)
    partial[b, 0:1, cols] = total / x.shape[1]


@kernel
def cast_middle[A: T.Scalar, E: T.Scalar](partial: Tensor[A, T.L[3]], out: Tensor[E, T.L[3]]) -> None:
    b, cols = block.index().y, block.tile(64)
    out[b, 0:1, cols] = partial[b, 0:1, cols].to(out.dtype)


@kernel
def max_middle[E: Ordered](x: Tensor[E, T.L[3]], out: Tensor[E, T.L[3]]) -> None:
    b, cols = block.index().y, block.tile(64)
    total = x[b, 0:1, cols]
    for r in pipelined(x.shape[1], 64):
        total = math.max(total, x[b, r, cols].max(axis=0, keepdims=True))
    out[b, 0:1, cols] = total


@kernel
def min_middle[E: Ordered](x: Tensor[E, T.L[3]], out: Tensor[E, T.L[3]]) -> None:
    b, cols = block.index().y, block.tile(64)
    total = x[b, 0:1, cols]
    for r in pipelined(x.shape[1], 64):
        total = math.min(total, x[b, r, cols].min(axis=0, keepdims=True))
    out[b, 0:1, cols] = total


@kernel
def argmax_middle[E: Ordered](x: Tensor[E, T.L[3]], out: Tensor[T.i32, T.L[3]]) -> None:
    """The first position of each column's largest value: a NaN ranks above every number, so once a NaN is held it
    stays, and a tie keeps the earlier position."""
    b, cols = block.index().y, block.tile(64)
    best = x[b, 0:1, cols]
    position = zeros(T.i32, 1, 64)
    for r in range(x.shape[1]):
        value = x[b, r : r + 1, cols]
        better = (best == best) & ((value != value) | (value > best))
        best = math.where(better, value, best)
        position = math.where(better, r, position)
    out[b, 0:1, cols] = position


@kernel
def argmin_middle[E: Ordered](x: Tensor[E, T.L[3]], out: Tensor[T.i32, T.L[3]]) -> None:
    """The first position of each column's smallest value, with the rule of `argmax_middle`."""
    b, cols = block.index().y, block.tile(64)
    best = x[b, 0:1, cols]
    position = zeros(T.i32, 1, 64)
    for r in range(x.shape[1]):
        value = x[b, r : r + 1, cols]
        better = (best == best) & ((value != value) | (value < best))
        best = math.where(better, value, best)
        position = math.where(better, r, position)
    out[b, 0:1, cols] = position


_KERNELS = {
    "sum": sum_middle,
    "max": max_middle,
    "min": min_middle,
    "mean": mean_middle,
    "argmax": argmax_middle,
    "argmin": argmin_middle,
}


def reduce(source: Tensor, op: Reduction, axis: int | None, keepdims: bool) -> Tensor:
    """The `op` of a device tensor over `axis`, or over every axis when it is None, in a new device tensor of the
    operand's type. Each reduced axis stays at extent one with `keepdims` and is dropped without it. A mean of an
    integer is refused, since its quotient is not an integer.
    """
    element = from_sketch(source.dtype)
    if op == "mean" and element.is_int:
        raise TypeError(
            f"mean of {element} is refused: an integer tensor has no float mean, so convert the tensor to a float "
            "first, such as float32, and take the mean of that"
        )
    rank = len(source.shape)
    if not 1 <= rank <= 3:
        raise TypeError(f"reduce takes a tensor of rank 1 to 3, and this tensor has rank {rank}")
    if op in ARGUMENTS:
        return _arg(source, op, axis, keepdims)
    if axis is None:
        result = source
        for a in range(rank):
            last = a == rank - 1
            result = _along(result, op, a, keepdims=True, out=element if last else _working(element, op))
        return result if keepdims else result._reshape(())
    if not -rank <= axis < rank:
        raise IndexError(f"axis {axis} is out of range for a tensor of rank {rank}")
    return _along(source, op, axis % rank, keepdims, out=element)


def _working(element: Dtype, op: Reduction) -> Dtype:
    """The type a fold runs in: f32 for a float of at most 32 bits in a sum or mean, the operand's type otherwise, and
    int32 for a position."""
    if op in ARGUMENTS:
        return I32
    return F32 if op in ("sum", "mean") and element.is_float and element.bits <= 32 else element


def _arg(source: Tensor, op: Reduction, axis: int | None, keepdims: bool) -> Tensor:
    """The int32 position of each row's extremum over `axis`, which NumPy's argmax and argmin give. With no axis the
    tensor is read flat, so the result is one position, as NumPy reads it."""
    rank = len(source.shape)
    if axis is None:
        count = 1
        for extent in source.shape:
            count *= extent
        found = _along(source._reshape((count,)), op, 0, keepdims=False, out=I32)
        return found._reshape((1,) * rank) if keepdims else found
    if not -rank <= axis < rank:
        raise IndexError(f"axis {axis} is out of range for a tensor of rank {rank}")
    return _along(source, op, axis % rank, keepdims, out=I32)


def _along(source: Tensor, op: Reduction, axis: int, keepdims: bool, out: Dtype) -> Tensor:
    """`source` reduced over one axis into `out`, with the axis moved to the middle of a rank-3 view for the kernel.
    The fold writes its working type, and `_cast` converts it once.
    """
    rank = len(source.shape)
    kept = [a for a in range(rank) if a != axis]
    order = [*kept[:1], axis, *kept[1:]]
    view = source.transpose(*order)
    lifted = {1: (1, *view.shape, 1), 2: (*view.shape, 1), 3: view.shape}[rank]
    outer, _, inner = lifted
    launch = Tiles((outer, inner), (1, 64))
    partial = source.device._empty(to_sketch(_working(from_sketch(source.dtype), op)), *(outer, 1, inner))
    _KERNELS[op](view._reshape(lifted), partial, launch=launch)
    result = _cast(partial, out, launch)
    if not keepdims:
        return result._reshape(tuple(source.shape[a] for a in kept))
    permuted = tuple(1 if a == axis else source.shape[a] for a in order)
    return result._reshape(permuted).transpose(*(order.index(a) for a in range(rank)))


def _cast(partial: Tensor, dtype: Dtype, launch: Tiles) -> Tensor:
    """`partial` in `dtype`: the same tensor when it already has that type, else one cast of it in new storage."""
    if from_sketch(partial.dtype) == dtype:
        return partial
    out = partial.device._empty(to_sketch(dtype), *partial.shape)
    cast_middle(partial, out, launch=launch)
    return out
