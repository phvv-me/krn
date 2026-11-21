from typing import overload

from ..._internals.operation import Services, compose, operation
from ...compiler.dtypes import INTEGERS, PY_INT
from ...compiler.ir import Binary as BinaryNode
from ...compiler.ir import Expr, Op
from ...errors import Span
from ...facts.targets import Target
from ...frontend.declarations import intercepted_by_capture
from ...frontend.tile import Rank, Tile
from ...types.numbers.integer import Integer
from ._lanes import _lanes
from ._operand_sets import Shape


def _exact_shift(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """`a << count` with the overflow checks of `checked_shl`. The count keeps its own integer type."""
    value, count = operands
    return lower.checked(BinaryNode(_lanes(value.dtype, shape), Op.SHL, value, count, span=span), explicit=True)


@overload
def checked_shl[I: Integer, J: Integer](a: I, count: J | int) -> I: ...


@overload
def checked_shl[I: Integer, J: Integer, D: Rank](a: Tile[I, D], count: Tile[J, D]) -> Tile[I, D]: ...


@overload
def checked_shl[I: Integer, J: Integer, D: Rank](a: Tile[I, D], count: J | int) -> Tile[I, D]: ...


@compose(_exact_shift, Target, operands=INTEGERS | {PY_INT})
@operation
def checked_shl[I: Integer, J: Integer](a: I | Tile[I], count: J | int | Tile[J]) -> I | Tile[I]:
    """`a << count` raising OverflowError when a count of the width or more shifts a nonzero value, or when a set bit
    leaves the type. A negative count is read as its unsigned value, so it counts as the width or more. The explicit
    form of `<<`, which gives zero for such a count and wraps modulo 2**bits. Elementwise on tiles."""
    intercepted_by_capture("math.checked_shl")
