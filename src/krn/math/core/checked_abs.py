import builtins
from typing import overload

from ..._internals.operation import Services, compose, operation
from ...compiler.dtypes import Kind
from ...compiler.ir import Const, Expr
from ...errors import ConstantOverflowError, Span
from ...facts.targets import Target
from ...frontend.declarations import intercepted_by_capture
from ...frontend.tile import Rank, Tile
from ...types.numbers.integer import Integer
from ._identity import _identity
from ._operand_sets import SIGNED, UNSIGNED, Shape
from ._select_negative import _select_negative


def _exact_absolute(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """`abs` with the overflow check of `checked_neg`: the minimum of a signed type raises, and a constant that does
    not fit raises before the kernel runs."""
    (x,) = operands
    if isinstance(x, Const):
        value = builtins.abs(x.value)
        if x.dtype.kind is Kind.SINT and not x.dtype.fits(value):
            raise ConstantOverflowError(span, f"abs({x.value}) does not fit {x.dtype}")
        return Const(x.type, value, span=span)
    return _select_negative(lower, x, span, lambda negation: lower.checked(negation, explicit=True))


@overload
def checked_abs[X: Integer](x: X) -> X: ...
@overload
def checked_abs[X: Integer, D: Rank](x: Tile[X, D]) -> Tile[X, D]: ...
@compose(_exact_absolute, Target, operands=SIGNED)
@compose(_identity, Target, operands=UNSIGNED)
@operation
def checked_abs[X: Integer](x: X | Tile[X]) -> X | Tile[X]:
    """Absolute value of an integer, raising OverflowError for the minimum of a signed type, whose magnitude does not
    fit its type. The explicit form of `abs`, which wraps. Elementwise on tiles."""
    intercepted_by_capture("math.checked_abs")
