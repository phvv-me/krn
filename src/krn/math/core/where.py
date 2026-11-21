from typing import overload

from ..._internals.operation import Services, compose_aligned, declaration, missing
from ...compiler.dtypes import U1
from ...compiler.ir import Expr, Select
from ...errors import CaptureError, Span
from ...facts.targets import Target
from ...frontend.declarations import intercepted_by_capture
from ...frontend.tensor import Tensor
from ...frontend.tile import Rank, Tile
from ...types.numbers.integer import u1
from ...types.numbers.scalar import Scalar
from ._lanes import _lanes
from ._operand_sets import Shape


def _where(lower: Services, operands: tuple[Expr | None, ...], shape: Shape, span: Span) -> Expr:
    """The select of `x` where the condition holds, else `y`: the two values must be one type, and the operands arrive
    aligned and adopted to it, so a literal takes the type of the other value."""
    condition, x, y = operands
    assert condition is not None and x is not None and y is not None  # `where` takes three operands
    if condition.dtype != U1:
        raise CaptureError(span, f"`where` needs a u1 condition, got {condition.type}; compare with <, > or ==")
    if x.dtype != y.dtype:
        raise CaptureError(span, f"`where` branches have types {x.type} and {y.type}; convert one with .to(...)")
    return Select(_lanes(x.dtype, shape), condition, x, y, span=span)


@overload
def where[E: Scalar](condition: u1 | bool, x: E | int | float, y: E | int | float) -> E: ...


@overload
def where[E: Scalar, D: Rank](condition: Tile[u1, D], x: Tile[E, D], y: Tile[E, D]) -> Tile[E, D]: ...


@overload
def where[E: Scalar, D: Rank](condition: Tile[u1, D], x: Tile[E, D], y: E | float) -> Tile[E, D]: ...


@overload
def where[E: Scalar, D: Rank](condition: Tensor[u1, D], x: Tensor[E, D], y: Tensor[E, D]) -> Tensor[E, D]: ...


@overload
def where[E: Scalar, D: Rank](condition: Tensor[u1, D], x: Tensor[E, D], y: E | float) -> Tensor[E, D]: ...


@overload
def where[E: Scalar, D: Rank](condition: Tile[u1, D], x: E | float, y: Tile[E, D]) -> Tile[E, D]: ...


@overload
def where[E: Scalar, D: Rank](condition: Tensor[u1, D], x: E | float, y: Tensor[E, D]) -> Tensor[E, D]: ...


@overload
def where[E: Scalar, D: Rank](condition: Tile[u1, D], x: Tile[E, D], y: Tile[E, D] | E | float) -> Tile[E, D]: ...


@overload
def where[E: Scalar, D: Rank](
    condition: Tensor[u1, D], x: Tensor[E, D], y: Tensor[E, D] | E | float
) -> Tensor[E, D]: ...


@overload
def where[E: Scalar, D: Rank, R: Rank, U: Rank](
    condition: Tile[u1, D], x: Tile[E, R] | E | int | float, y: Tile[E, U] | E | int | float
) -> Tile[E]: ...


@overload
def where[E: Scalar, D: Rank, R: Rank, U: Rank](
    condition: Tensor[u1, D], x: Tensor[E, R] | E | int | float, y: Tensor[E, U] | E | int | float
) -> Tensor[E]: ...


@overload
def where[E: Scalar](
    condition: u1 | bool | Tile[u1] | Tensor[u1],
    x: E | int | float | Tile[E] | Tensor[E],
    y: E | int | float | Tile[E] | Tensor[E],
) -> E | Tile[E] | Tensor[E]: ...


@missing(
    instead="where takes a u1 condition and two values of one type: compare with <, > or ==, and convert the values"
)
@compose_aligned(_where, Target)
@declaration
def where[E: Scalar](
    condition: u1 | bool | Tile[u1] | Tensor[u1],
    x: E | int | float | Tile[E] | Tensor[E],
    y: E | int | float | Tile[E] | Tensor[E],
) -> E | Tile[E] | Tensor[E]:
    """Elementwise `x` where the condition holds, else `y`; the operands broadcast like `+`."""
    intercepted_by_capture("math.where")
