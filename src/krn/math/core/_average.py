from collections.abc import Sequence

from ...compiler.ir import Binary as BinaryNode
from ...compiler.ir import Const, Expr, Op
from ...errors import Span


def _average(args: Sequence[Expr], span: Span) -> Expr:
    """The average of a and b rounded half up, floor((a + b + 1) / 2), as (a >> 1) + (b >> 1) + the odd bit of a | b:
    no intermediate sum exists, so it cannot overflow for any integer type."""
    a, b = args
    dtype = a.dtype
    one = Const(dtype, 1, span=span)
    halves = BinaryNode(
        dtype,
        Op.ADD,
        BinaryNode(dtype, Op.SHR, a, one, span=span),
        BinaryNode(dtype, Op.SHR, b, one, span=span),
        span=span,
    )
    rounding = BinaryNode(dtype, Op.AND, BinaryNode(dtype, Op.OR, a, b, span=span), one, span=span)
    return BinaryNode(dtype, Op.ADD, halves, rounding, span=span)
