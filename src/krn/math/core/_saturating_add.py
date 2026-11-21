from collections.abc import Sequence

from ...compiler.dtypes import U1, Kind
from ...compiler.ir import Binary as BinaryNode
from ...compiler.ir import Const, Expr, Op, Select
from ...errors import Span


def _saturating_add(args: Sequence[Expr], span: Span) -> Expr:
    """`a + b` clamped to the type's range. The test compares b with the room left in a, so the sum is only computed
    when it fits: no operation overflows, which matters because signed overflow is undefined behavior on the GPUs."""
    a, b = args
    dtype = a.dtype
    if dtype.kind is Kind.UINT:
        top = Const(dtype, (1 << dtype.bits) - 1, span=span)
        room = BinaryNode(dtype, Op.SUB, top, b, span=span)
        grow = BinaryNode(dtype, Op.ADD, a, b, span=span)
        return Select(dtype, BinaryNode(U1, Op.GT, a, room, span=span), top, grow, span=span)
    high = (1 << (dtype.bits - 1)) - 1
    top = Const(dtype, high, span=span)
    bottom = BinaryNode(dtype, Op.SUB, Const(dtype, -high, span=span), Const(dtype, 1, span=span), span=span)
    zero = Const(dtype, 0, span=span)
    upward = BinaryNode(
        U1,
        Op.LAND,
        BinaryNode(U1, Op.GT, b, zero, span=span),
        BinaryNode(U1, Op.GT, a, BinaryNode(dtype, Op.SUB, top, b, span=span), span=span),
        span=span,
    )
    downward = BinaryNode(
        U1,
        Op.LAND,
        BinaryNode(U1, Op.LT, b, zero, span=span),
        BinaryNode(U1, Op.LT, a, BinaryNode(dtype, Op.SUB, bottom, b, span=span), span=span),
        span=span,
    )
    total = BinaryNode(dtype, Op.ADD, a, b, span=span)
    return Select(dtype, upward, top, Select(dtype, downward, bottom, total, span=span), span=span)
