from collections.abc import Sequence

from ..._internals.operation import Services, compose, operation
from ...compiler.dtypes import INTEGERS, U1
from ...compiler.ir import Binary as BinaryNode
from ...compiler.ir import Const, Expr, Op, Select
from ...errors import Span
from ...facts.targets import Target
from ...types.numbers.integer import Integer
from ._general import _general
from .where import where


def _ceiling_division(args: Sequence[Expr], span: Span) -> Expr:
    """The quotient rounded up: floor(a / b) plus one when the remainder is nonzero. No target admits a native ceiling
    division, so this is the lowering everywhere. It never forms `a + b - 1` or negates `a`, so the only quotient that
    leaves the type is the signed minimum over -1, the one the floor division itself must refuse."""
    a, b = args
    dtype = a.dtype
    zero = Const(dtype, 0, span=span)
    remainder = BinaryNode(U1, Op.NE, BinaryNode(dtype, Op.MOD, a, b, span=span), zero, span=span)
    rounding = Select(dtype, remainder, Const(dtype, 1, span=span), zero, span=span)
    return BinaryNode(dtype, Op.ADD, BinaryNode(dtype, Op.DIV, a, b, span=span), rounding, span=span)


def _divide_checked(lower: Services, operands: Sequence[Expr], span: Span) -> None:
    """The guards of the division the ceiling quotient runs: a zero divisor, and the signed minimum over -1."""
    a, b = operands
    lower.checked(BinaryNode(a.dtype, Op.DIV, a, b, span=span))


@compose(_general("cdiv", _ceiling_division, guard=_divide_checked), Target, operands=INTEGERS)
@operation
def cdiv[I: Integer](a: I, b: I | int) -> I:
    """The smallest integer not below a / b, exact for every value of the type and for either sign.

    A zero divisor raises ZeroDivisionError, and a quotient outside the type raises OverflowError, which only the
    signed minimum divided by -1 does.
    """
    quotient = a // b
    return quotient + where(a % b != 0, b // b, b - b)
