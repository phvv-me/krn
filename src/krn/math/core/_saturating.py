from collections.abc import Sequence

from ...compiler.dtypes import U1, Kind
from ...compiler.ir import Binary as BinaryNode
from ...compiler.ir import Select
from ._base import Const, Expr, Op, Span


def saturated(op: Op, args: Sequence[Expr], span: Span) -> Expr:
    """`a + b` or `a - b` clamped to the type's range.

    The test compares `a` with the room that `b` leaves, so the result is only used where it fits."""
    a, b = args
    dtype = a.dtype
    total, zero = BinaryNode(dtype, op, a, b, span=span), Const(dtype, 0, span=span)
    undo, up, down = (Op.SUB, Op.GT, Op.LT) if op is Op.ADD else (Op.ADD, Op.LT, Op.GT)
    if dtype.kind is Kind.UINT and op is Op.SUB:
        return Select(dtype, BinaryNode(U1, Op.LT, a, b, span=span), zero, total, span=span)
    high = (1 << (dtype.bits - (dtype.kind is not Kind.UINT))) - 1
    top = Const(dtype, high, span=span)
    above = BinaryNode(U1, Op.GT, a, BinaryNode(dtype, undo, top, b, span=span), span=span)
    if dtype.kind is Kind.UINT:
        return Select(dtype, above, top, total, span=span)
    bottom = Const(dtype, -high - 1, span=span)
    below = BinaryNode(U1, Op.LT, a, BinaryNode(dtype, undo, bottom, b, span=span), span=span)
    upward = BinaryNode(U1, Op.LAND, BinaryNode(U1, up, b, zero, span=span), above, span=span)
    downward = BinaryNode(U1, Op.LAND, BinaryNode(U1, down, b, zero, span=span), below, span=span)
    return Select(dtype, upward, top, Select(dtype, downward, bottom, total, span=span), span=span)
