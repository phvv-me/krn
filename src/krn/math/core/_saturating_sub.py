from collections.abc import Sequence

from ...compiler.dtypes import U1, Kind
from ...compiler.ir import Binary as BinaryNode
from ...compiler.ir import Const, Expr, Op, Select
from ...errors import Span


def _saturating_sub(args: Sequence[Expr], span: Span) -> Expr:
    """`a - b` clamped to the type's range. The subtraction is only computed when it fits, as in `_saturating_add`."""
    a, b = args
    dtype = a.dtype
    zero = Const(dtype, 0, span=span)
    if dtype.kind is Kind.UINT:
        return Select(
            dtype, BinaryNode(U1, Op.LT, a, b, span=span), zero, BinaryNode(dtype, Op.SUB, a, b, span=span), span=span
        )
    high = (1 << (dtype.bits - 1)) - 1
    top = Const(dtype, high, span=span)
    bottom = Const(dtype, -high - 1, span=span)
    upward = BinaryNode(
        U1,
        Op.LAND,
        BinaryNode(U1, Op.LT, b, zero, span=span),
        BinaryNode(U1, Op.GT, a, BinaryNode(dtype, Op.ADD, top, b, span=span), span=span),
        span=span,
    )
    downward = BinaryNode(
        U1,
        Op.LAND,
        BinaryNode(U1, Op.GT, b, zero, span=span),
        BinaryNode(U1, Op.LT, a, BinaryNode(dtype, Op.ADD, bottom, b, span=span), span=span),
        span=span,
    )
    total = BinaryNode(dtype, Op.SUB, a, b, span=span)
    return Select(dtype, upward, top, Select(dtype, downward, bottom, total, span=span), span=span)
