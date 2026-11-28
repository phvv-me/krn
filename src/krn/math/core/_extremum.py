import builtins

from ..._internals.operation import Builder
from ...compiler.ir import Fn, Math, Select
from ...errors import CaptureError
from ._base import Const, Expr, Op, Services, Span
from ._lanes import _lanes
from ._operand_sets import Shape


def _extremum(name: str) -> Builder:
    """The larger or smaller of two numbers of one type. A float is the IR extremum, which propagates a NaN; an
    integer is a compare and a select, and a constant pair folds in Python."""
    pick_max = name == "max"
    fn, op = (Fn.MAXIMUM, Op.GT) if pick_max else (Fn.MINIMUM, Op.LT)
    keep = builtins.max if pick_max else builtins.min

    def lowered(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
        a, b = operands
        if a.dtype != b.dtype:
            raise CaptureError(span, f"`{name}` needs operands of one type, got {a.dtype} and {b.dtype}")
        if isinstance(a, Const) and isinstance(b, Const) and a.dtype.is_py:
            return Const(a.dtype, keep(a.value, b.value), span=span)
        if a.dtype.is_float:
            return Math(_lanes(a.dtype, shape), fn, (a, b), span=span)
        a, b = lower.temporary(a), lower.temporary(b)
        comparison = lower.binary(op, a, b)
        if isinstance(comparison, Const):
            return lower.coerce(a if comparison.value else b, a.dtype)
        return Select(_lanes(a.dtype, shape), comparison, a, b, span=span)

    return lowered
