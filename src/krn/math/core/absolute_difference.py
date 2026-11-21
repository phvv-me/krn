from collections.abc import Sequence

from ...compiler.dtypes import U1, Kind, uint
from ...compiler.ir import Binary as BinaryNode
from ...compiler.ir import Expr, Fn, Math, Op, Select, Truncate
from ...errors import Span


def absolute_difference(args: Sequence[Expr], span: Span) -> Expr:
    """The magnitude of a - b. A signed pair is ordered by value, then both operands are read as their unsigned bits and
    subtracted modulo 2**bits: that difference is the exact magnitude, which fits the unsigned type."""
    a, b = args
    dtype = a.dtype
    if dtype.is_float:
        return Math(dtype, Fn.ABS, (BinaryNode(dtype, Op.SUB, a, b, span=span),), span=span)
    ordered = BinaryNode(U1, Op.GT, a, b, span=span)
    if dtype.kind is Kind.SINT:
        result = uint(dtype.bits)
        a, b = Truncate(result, a, span=span), Truncate(result, b, span=span)
        subtract = Op.WSUB
    else:
        result, subtract = dtype, Op.SUB
    return Select(
        result,
        ordered,
        BinaryNode(result, subtract, a, b, span=span),
        BinaryNode(result, subtract, b, a, span=span),
        span=span,
    )
