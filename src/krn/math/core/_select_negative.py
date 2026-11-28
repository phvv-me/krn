from collections.abc import Callable

from ...compiler.dtypes import PY_INT
from ...compiler.ir import Select
from ...compiler.ir import Unary as UnaryNode
from ._base import Const, Expr, Op, Services, Span


def _select_negative(lower: Services, x: Expr, span: Span, check: Callable[[UnaryNode], Expr]) -> Expr:
    """`-x` where `x` is negative, else `x`, with the negation passed through `check`."""
    x = lower.temporary(x)
    negative = lower.binary(Op.LT, x, Const(PY_INT, 0, span=span))
    negated = check(UnaryNode(x.type, Op.NEG, x, span=span))
    return Select(x.type, negative, negated, x, span=span)
