from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TypeGuard

from .dtypes import U1, Dtype, Kind
from .ir import Binary, Cast, Const, Expr, Intrinsic, Math, Op, Select, Unary, ValueType
from .operators import BINARY, WRAPPING
from .validity import children

_PARTIAL = (Op.DIV, Op.MOD, Op.SHL, Op.SHR)
_FOLDS: dict[Op, Callable[..., int | bool]] = {
    op: function for op, function in {**BINARY, **WRAPPING}.items() if op not in _PARTIAL
}


def operations(expr: Expr, leaves: tuple[Expr, ...] = ()) -> int:
    """The operations an expression emits, without those of the `leaves` it reads (the same objects).

    These are arithmetic, comparisons, selects, conversions and calls."""
    if any(expr is leaf for leaf in leaves):
        return 0
    own = isinstance(expr, Binary | Unary | Math | Select | Cast | Intrinsic)
    return own + sum(operations(child, leaves) for child in children(expr))


def _integral(dtype: ValueType) -> TypeGuard[Dtype]:
    return isinstance(dtype, Dtype) and (dtype.is_int or dtype.kind is Kind.PY_INT)


def _constants(operands: Sequence[Expr]) -> tuple[int | float | bool, ...] | None:
    """The values of the operands when every one is an integer or bool constant, else None."""
    values = [e.value for e in operands if isinstance(e, Const) and _integral(e.type)]
    return tuple(values) if len(values) == len(operands) else None


def fold(expr: Expr) -> Expr:
    """Replace each integer or bool operation whose operands are all constants by its value.

    A logical operation with one constant operand becomes the other operand or that constant."""
    match expr:
        case Binary(op=op, lhs=lhs, rhs=rhs):
            lhs, rhs = fold(lhs), fold(rhs)
            values = _constants((lhs, rhs))
            if op in _FOLDS and values is not None and _integral(expr.type):
                result = _FOLDS[op](*values)
                held = result if isinstance(result, bool) else expr.type.wrapped(result)
                return Const(expr.type, held, span=expr.span)
            if op in (Op.LAND, Op.LOR):
                for known, other in ((lhs, rhs), (rhs, lhs)):
                    if isinstance(known, Const):
                        decides = op is Op.LOR
                        return Const(U1, decides, span=expr.span) if known.value == decides else other
            return replace(expr, lhs=lhs, rhs=rhs)
        case Select(cond=cond, then=then, orelse=orelse):
            cond = fold(cond)
            if isinstance(cond, Const):
                return fold(then if cond.value else orelse)
            return replace(expr, cond=cond, then=fold(then), orelse=fold(orelse))
        case _:
            return expr
