import warnings
from math import prod

from .. import Kernel, Tensor, Tile, Vector, kernel, math
from .. import types as T
from ..compiler.dtypes import folded, from_sketch, to_sketch
from ..errors import PerformanceWarning
from ..frontend.tensor import Reduction
from ..tracing import PACKAGE
from .held import held


@kernel
def fold_all[E: T.Scalar, R: T.Scalar](x: Vector[E], out: Vector[R], *, op: Kernel[..., R]) -> None:
    """`op` of every element of the vector: one declared reduction, which the compiler cuts into chunks."""
    out[0] = op(x[:])


@kernel
def _sum[E: T.Scalar](line: Tile[E]):
    return line.sum(keepdims=False)


_WHOLE = {"sum": _sum, "mean": math.mean, "max": math.amax, "min": math.amin}


def axis_index(axis: int, rank: int) -> int:
    """The nonnegative index of an existing tensor axis."""
    if not -rank <= axis < rank:
        raise IndexError(f"axis {axis} is out of range for a tensor of rank {rank}")
    return axis % rank


@held
def reduce(source: Tensor, op: Reduction, axis: int | None, keepdims: bool) -> Tensor:
    """The `op` of every element of a device tensor, in a new tensor of no axes, or of ones with `keepdims`.

    The result has the operand's type, or int32 for a sum of flags, which counts them."""
    element, rank = from_sketch(source.dtype), len(source.shape)
    if op not in _WHOLE or not (axis is None or (rank == 1 and axis_index(axis, rank) == 0)):
        raise TypeError(
            f"a device tensor takes the sum, mean, max or min of all its elements, not {op} over axis {axis}: write a "
            f"kernel for it, such as `for r in items(out): out[r] = x[r, :].{op}()`"
        )
    if op == "mean" and element.is_int:
        raise TypeError(f"mean of {element} is refused: an integer tensor has no float mean, so convert it first")
    out = source.device._empty(to_sketch(folded(element)[1] if op == "sum" else element), 1)
    fold_all(flat(source), out, op=_WHOLE[op])
    return out._reshape((1,) * rank if keepdims else ())


def flat(source: Tensor) -> Tensor:
    """`source` as one vector of its elements: the view itself when its elements are row-major, else a dense copy, which
    warns with its bytes (CONTRIBUTING rule 48: nothing is copied silently)."""
    count, shape = prod(source.shape), source.shape
    if source.view.element_strides == tuple(prod(shape[axis + 1 :]) for axis in range(len(shape))):
        return source._reshape((count,))
    element = from_sketch(source.dtype)
    warnings.warn(
        f"the call copies {count} {element} elements ({count * element.bits // 8} bytes) of a view of shape {shape}, "
        "since its elements are not row-major and it reads them as one vector",
        PerformanceWarning,
        skip_file_prefixes=(PACKAGE,),
    )
    return source.copy()._reshape((count,))
