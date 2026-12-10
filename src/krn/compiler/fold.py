import operator
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TypeGuard

from .dtypes import U1, Dtype, Kind
from .ir import Binary, Cast, Const, Expr, Intrinsic, Math, Op, Select, Unary, ValueType
from .validity import children

_FOLDS: dict[Op, Callable[..., int | bool]] = {
    Op.ADD: operator.add,
    Op.SUB: operator.sub,
    Op.MUL: operator.mul,
    Op.WADD: operator.add,
    Op.WSUB: operator.sub,
    Op.WMUL: operator.mul,
    Op.AND: operator.and_,
    Op.OR: operator.or_,
    Op.XOR: operator.xor,
    Op.LT: operator.lt,
    Op.LE: operator.le,
    Op.GT: operator.gt,
    Op.GE: operator.ge,
    Op.EQ: operator.eq,
    Op.NE: operator.ne,
    Op.LAND: lambda a, b: a and b,
    Op.LOR: lambda a, b: a or b,
}


def operations(expr: Expr, leaves: tuple[Expr, ...] = ()) -> int:
    """The operations an expression emits: arithmetic, comparisons, selects, conversions and calls, without those of
    the `leaves` it reads (the same objects)."""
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


def _wrapped(dtype: Dtype, value: int | bool) -> int:
    """An integer result in its type, wrapped as two's complement, which is what the compiled text computes."""
    span = 1 << dtype.bits
    if dtype.kind is Kind.UINT:
        return int(value) % span
    return (int(value) + span // 2) % span - span // 2


def fold(expr: Expr) -> Expr:
    """Replace each integer or bool operation whose operands are all constants by its value, and each logical operation
    with one constant operand by the other operand or by its constant."""
    match expr:
        case Binary(op=op, lhs=lhs, rhs=rhs):
            lhs, rhs = fold(lhs), fold(rhs)
            values = _constants((lhs, rhs))
            if op in _FOLDS and values is not None and _integral(expr.type):
                result = _FOLDS[op](*values)
                if isinstance(result, bool):
                    return Const(expr.type, result, span=expr.span)
                if expr.type.kind is Kind.PY_INT:
                    return Const(expr.type, result, span=expr.span)
                return Const(expr.type, _wrapped(expr.type, result), span=expr.span)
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
