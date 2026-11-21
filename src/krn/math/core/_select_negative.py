from collections.abc import Callable

from ..._internals.operation import Services
from ...compiler.dtypes import PY_INT
from ...compiler.ir import Const, Expr, Op, Select
from ...compiler.ir import Unary as UnaryNode
from ...errors import Span


def _select_negative(lower: Services, x: Expr, span: Span, check: Callable[[UnaryNode], Expr]) -> Expr:
    """`-x` where `x` is negative, else `x`, with the negation passed through `check`."""
    x = lower.temporary(x)  # the test, the negation and the select each read it
    negative = lower.binary(Op.LT, x, Const(PY_INT, 0, span=span))
    negated = check(UnaryNode(x.type, Op.NEG, x, span=span))
    return Select(x.type, negative, negated, x, span=span)
