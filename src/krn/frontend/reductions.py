"""The reductions of a tile, one operation each: `sum`, `prod`, `mean`, `norm`, `logsumexp`, `max` and `min`.

A call reduces `axis` (default -1) and keeps or drops it with `keepdims`. Its accumulator and its result are type
parameters bound by keyword, `Acc=` and `D=`, as rule 7 binds them. The result is the operand's type unless `D=` names
another. The accumulator is f32 for a float of at most 32 bits, f64 for a float64, and the operand's type for an
integer, unless `Acc=` names one. The two keywords are independent: `Acc=` never changes the result, and `D=` never
changes the accumulator. Each conversion into the accumulator and out of it is checked as `.to(...)` is.

The lane order of a float sum is the core's (`_internals/nvvm/reduce_tree.py`), so a target reorders a reduction only as
the numeric scope allows. Each operation's row is its one definition: the policy, the keywords and the IR it builds.
"""

from types import FunctionType

from krn._internals.operation import AlignedBuilder, Services, compose_aligned, operation
from krn.compiler.dtypes import F32, I32, Dtype
from krn.compiler.ir import Arange, Const, Expr, Fn, Op, Reduction, Select, Serves, TileType
from krn.errors import CaptureError, Span
from krn.facts.targets import Target
from krn.frontend.tile import Tile
from krn.types.numbers.integer import i32
from krn.types.numbers.scalar import Scalar

from .declarations import intercepted_by_capture

type Shape = tuple[int, ...] | None
type Args = tuple[Expr | None, ...]


def is_reduction(function: FunctionType) -> bool:
    """Whether an operation is one of the reductions: those declared in this module."""
    return function.__module__ == __name__


def accumulation(element: Dtype, acc: Dtype | None, result: Dtype | None, name: str, span: Span) -> tuple[Dtype, Dtype]:
    """The accumulator and the result of an arithmetic reduction of `element`, each defaulted on its own: `Acc=` names
    the accumulator and `D=` the result, and neither changes the other. A float cannot accumulate in an integer."""
    if acc is None:
        acc = F32 if element.is_float and element.bits <= 32 else element
    if element.is_float and acc.is_int:
        raise CaptureError(
            span, f"`.{name}()` cannot accumulate {element} in {acc}: convert the operand with .to(...) first"
        )
    return acc, element if result is None else result


def _convert(services: Services, dtype: Dtype, value: Expr) -> Expr:
    """`value` converted to `dtype` with the range checks `.to(dtype)` makes."""
    return services.checked(services.convert(dtype, value))


def _constant(arg: Expr | None, default: int | bool, span: Span, what: str) -> int:
    """The value of a capture-time argument, or its default when the call leaves it out."""
    if arg is None:
        return int(default)
    if not isinstance(arg, Const):
        raise CaptureError(span, f"`{what}` must be a constant")
    return int(arg.value)


def _tile(name: str, args: Args, span: Span, *, floats: bool) -> tuple[Expr, int, bool, Dtype]:
    """The tile a reduction reduces, its axis as a non-negative index, its keepdims and its element type. A reduction
    that needs floats refuses an integer tile by name, as the float functions do."""
    base, axis, keepdims, *_ = args  # the type arguments follow, and each reads its binding from the services
    if base is None or not isinstance(base.type, TileType):
        raise CaptureError(span, f".{name}() reduces a tile, got {base.type if base is not None else 'nothing'}")
    rank = len(base.type.shape)
    index = _constant(axis, -1, span, "axis")
    if not -rank <= index < rank:
        raise CaptureError(span, f"axis {index} is out of range for a rank-{rank} tile")
    element = base.dtype
    if floats and not element.is_float:
        raise CaptureError(span, f"{name} needs a float tile, got {element}: convert the operand with .to(T.f32) first")
    return base, index % rank, bool(_constant(keepdims, False, span, "keepdims")), element


def _fold(name: str, op: Reduction, floats: bool = False) -> AlignedBuilder:
    """A reduction that folds the operand in its accumulator and returns its result type, with the lane tree of `op`."""

    def build(services: Services, args: Args, _shape: Shape, span: Span) -> Expr:
        base, axis, keepdims, element = _tile(name, args, span, floats=floats)
        accumulator, result = accumulation(element, services.bound("A"), services.bound("R"), name, span)
        operand = _convert(services, accumulator, base)
        return _convert(services, result, services.reduce(op, operand, axis, keepdims))

    return build


def _extremum(name: str, op: Reduction) -> AlignedBuilder:
    """A maximum or minimum of the lanes: no accumulator and no result type, since it keeps the element type."""

    def build(services: Services, args: Args, _shape: Shape, span: Span) -> Expr:
        base, axis, keepdims, _ = _tile(name, args, span, floats=False)
        return services.reduce(op, base, axis, keepdims)

    return build


def _mean(services: Services, args: Args, _shape: Shape, span: Span) -> Expr:
    """`SUM / COUNT` in the accumulator, so the sum rounds as `Acc=` names and the quotient once. The count is the one
    the empty check reads, so each row is counted once."""
    base, axis, keepdims, element = _tile("mean", args, span, floats=True)
    accumulator, result = accumulation(element, services.bound("A"), services.bound("R"), "mean", span)
    operand = _convert(services, accumulator, base)
    total = services.reduce(Reduction.SUM, operand, axis, keepdims)
    count = services.reduce(Reduction.COUNT, operand, axis, keepdims, serves=Serves.MEAN)
    return _convert(services, result, services.binary(Op.DIV, total, services.convert(operand.dtype, count)))


def _norm(services: Services, args: Args, _shape: Shape, span: Span) -> Expr:
    """The Euclidean norm: the square root of the sum of squares, folded in the accumulator."""
    base, axis, keepdims, element = _tile("norm", args, span, floats=True)
    accumulator, result = accumulation(element, services.bound("A"), services.bound("R"), "norm", span)
    operand = _convert(services, accumulator, base)
    squares = services.binary(Op.MUL, operand, operand)
    total = services.reduce(Reduction.SUM, squares, axis, keepdims)
    return _convert(services, result, services.math(Fn.SQRT, [total]))


def _logsumexp(services: Services, args: Args, _shape: Shape, span: Span) -> Expr:
    """log(sum(e^x)) over the axis, computed stably: the row maximum is subtracted before the exponentials, and added
    back after the logarithm."""
    base, axis, keepdims, element = _tile("logsumexp", args, span, floats=True)
    accumulator, result = accumulation(element, services.bound("A"), services.bound("R"), "logsumexp", span)
    operand = _convert(services, accumulator, base)

    def total(x: Expr) -> Expr:
        return services.reduce(Reduction.SUM, x, axis, keepdims)

    def shifted(top: Expr) -> Expr:
        return services.math(Fn.EXP, [services.binary(Op.SUB, operand, top)])

    top = services.row_maximum(operand, axis, "logsumexp")
    shift = top if keepdims else services.reduce(Reduction.MAX, operand, axis, False)
    logsum = services.math(Fn.LOG, [total(shifted(top))])
    return _convert(services, result, services.binary(Op.ADD, logsum, shift))


@compose_aligned(_fold("sum", Reduction.SUM), Target)
@operation
def sum[S: Scalar, A: Scalar, R: Scalar](
    x: S, axis: int = -1, keepdims: bool = False, *, Acc: type[A] | None = None, D: type[R] | None = None
) -> S:
    """Sum over an axis, in the accumulator policy of this module: `Acc=` names the accumulator and `D=` the result."""
    intercepted_by_capture("sum")


@compose_aligned(_fold("prod", Reduction.PROD), Target)
@operation
def prod[S: Scalar, A: Scalar, R: Scalar](
    x: S, axis: int = -1, keepdims: bool = False, *, Acc: type[A] | None = None, D: type[R] | None = None
) -> S:
    """Product over an axis, in the accumulator policy of this module: `Acc=` names the accumulator, `D=` the result."""
    intercepted_by_capture("prod")


@compose_aligned(_mean, Target)
@operation
def mean[F: Scalar, A: Scalar, R: Scalar](
    x: F, axis: int = -1, keepdims: bool = False, *, Acc: type[A] | None = None, D: type[R] | None = None
) -> F:
    """Mean of the valid lanes over an axis, for float tiles only. An f32 accumulator rounds: 2**24 + 1 is 16777216."""
    intercepted_by_capture("mean")


@compose_aligned(_norm, Target)
@operation
def norm[F: Scalar, A: Scalar, R: Scalar](
    x: F, axis: int = -1, keepdims: bool = False, *, Acc: type[A] | None = None, D: type[R] | None = None
) -> F:
    """Euclidean norm over an axis, for float tiles only: the square root of the sum of squares in the accumulator."""
    intercepted_by_capture("norm")


@compose_aligned(_logsumexp, Target)
@operation
def logsumexp[F: Scalar, A: Scalar, R: Scalar](
    x: F, axis: int = -1, keepdims: bool = False, *, Acc: type[A] | None = None, D: type[R] | None = None
) -> F:
    """log(sum(e^x)) over an axis, computed stably, for float tiles only. A row with a NaN or +inf score raises
    ValueError, and a row whose every score is -inf or that has no valid element raises ZeroDivisionError."""
    intercepted_by_capture("logsumexp")


@compose_aligned(_extremum("max", Reduction.MAX), Target)
@operation
def max[S: Scalar](x: S, axis: int = -1, keepdims: bool = False) -> S:
    """Maximum over an axis; a logical row with no valid lane is refused."""
    intercepted_by_capture("max")


@compose_aligned(_extremum("min", Reduction.MIN), Target)
@operation
def min[S: Scalar](x: S, axis: int = -1, keepdims: bool = False) -> S:
    """Minimum over an axis; a logical row with no valid lane is refused."""
    intercepted_by_capture("min")


def _arg(name: str, op: Reduction) -> AlignedBuilder:
    """The int32 position of the first `op` extremum of each row. A position holds the extremum when it equals the row's
    extremum, or when both are NaN, since a NaN ranks above every number; the lowest such position wins, so a tie keeps
    the first index. The extremum is folded in the operand's type, and the positions are the lanes of an arange."""

    def build(services: Services, args: Args, _shape: Shape, span: Span) -> Expr:
        base, axis, keepdims, _ = _tile(name, args, span, floats=False)
        top = services.reduce(op, base, axis, True)
        both_nan = services.binary(Op.LAND, services.binary(Op.NE, base, base), services.binary(Op.NE, top, top))
        hit = services.binary(Op.LOR, services.binary(Op.EQ, base, top), both_nan)
        positions = Arange(TileType(I32, base.shape), axis, Const(I32, 0, span=span), span=span)
        chosen = Select(TileType(I32, base.shape), hit, positions, Const(I32, base.shape[axis], span=span), span=span)
        return services.reduce(Reduction.MIN, chosen, axis, keepdims)

    return build


@compose_aligned(_arg("argmax", Reduction.MAX), Target)
@operation
def argmax[S: Scalar](x: Tile[S], axis: int = -1, keepdims: bool = False) -> Tile[i32]:
    """Index of the first largest element over an axis: a NaN ranks above every number, so the first NaN wins when a row
    has one, and a tie keeps the lowest index."""
    intercepted_by_capture("argmax")


@compose_aligned(_arg("argmin", Reduction.MIN), Target)
@operation
def argmin[S: Scalar](x: Tile[S], axis: int = -1, keepdims: bool = False) -> Tile[i32]:
    """Index of the first smallest element over an axis: a NaN ranks above every number, so the first NaN wins when a
    row has one, and a tie keeps the lowest index."""
    intercepted_by_capture("argmin")
