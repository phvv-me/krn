from typing import overload

from ..._internals.operation import Services, compose, operation
from ...compiler.dtypes import INTEGERS
from ...compiler.ir import Cast, Expr
from ...errors import CaptureError, Span
from ...facts.targets import Target
from ...frontend.declarations import intercepted_by_capture
from ...frontend.tile import Rank, Tile
from ...types.numbers.integer import Integer
from ._lanes import _lanes
from ._operand_sets import Shape


def _exact_cast(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """`x` converted to the integer type that `to=` binds `I` to, with the range check of `checked_cast`."""
    dtype = lower.bound("I")
    if dtype is None:
        raise CaptureError(span, "`checked_cast` needs the integer type to convert to, given as `to=`")
    return lower.checked(Cast(_lanes(dtype, shape), operands[0], span=span), explicit=True)


@overload
def checked_cast[I: Integer, J: Integer](x: J, to: type[I]) -> I: ...


@overload
def checked_cast[I: Integer, J: Integer, D: Rank](x: Tile[J, D], to: type[I]) -> Tile[I, D]: ...


@compose(_exact_cast, Target, operands=INTEGERS)
@operation
def checked_cast[I: Integer](x: Integer | Tile[Integer], to: type[I]) -> I | Tile[I]:
    """The integer `x` in the integer type `to`, raising OverflowError when it does not fit: 300 raises in `u8`, where
    `.to(T.u8)` keeps the low bits and gives 44. Elementwise on tiles."""
    intercepted_by_capture("math.checked_cast")
