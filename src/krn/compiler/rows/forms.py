"""The forms in which a pass leaves a local: a choice, the better of two values, or a total and one term more."""

from dataclasses import replace

from ..dtypes import PY_INT, U1
from ..ir import Binary, Const, Expr, Math, Op, Reduction, Select
from .constants import ADDS, EXTREMES, NEUTRAL, SUBTRACTS
from .terms import Place, as_type, negated, reads, simple

FLAGS = {Op.LOR: True, Op.OR: True, Op.LAND: False, Op.AND: False}
JOINED = {Reduction.SUM: ADDS, Reduction.PROD: (Op.MUL, Op.WMUL)}


def apart(var: Place, one: Expr, other: Expr) -> tuple[Expr, Expr] | None:
    """`one` and `other` with the one that reads `var` first, None where not exactly one of them does."""
    match var in reads(one), var in reads(other):
        case True, False:
            return one, other
        case False, True:
            return other, one
    return None


def choice(value: Expr, var: Place) -> tuple[Expr, Expr] | None:
    """When a pass that leaves `value` changes `var`, and to what; None where `value` is no such choice."""
    match value:
        case Select(cond=cond, then=then, orelse=orelse) if orelse == var:
            if var not in reads(then):
                return cond, then
            if (inner := choice(then, var)) is not None:
                return Binary(U1, Op.LAND, cond, inner[0], span=value.span), inner[1]
        case Select(cond=cond, then=then, orelse=orelse) if then == var and var not in reads(orelse):
            return negated(cond), orelse
        case Binary(type=kind, op=op, lhs=lhs, rhs=rhs) if kind == U1 and op in FLAGS and var in (lhs, rhs):
            if (parts := apart(var, lhs, rhs)) is not None:
                return parts[1] if FLAGS[op] else negated(parts[1]), Const(U1, FLAGS[op], span=value.span)
    return None


def rival(value: Expr, var: Place) -> Expr | None:
    """What `var` itself is compared with in `value`, None where `value` is not the better of the two."""
    match value:
        case Math(fn=fn, args=(one, other)) if fn in EXTREMES and var in (one, other):
            return other if one == var else one
    return None


def term(value: Expr, var: Place, kind: Reduction) -> Expr | None:
    """What a pass that leaves `value` in the total `var` gives it, None where it is no total."""
    if value == var:
        return as_type(var.dtype, Const(PY_INT, NEUTRAL[kind], span=value.span))
    match value:
        case Binary(op=op, lhs=lhs, rhs=rhs) if op in JOINED[kind] and (parts := apart(var, lhs, rhs)) is not None:
            if (given := term(parts[0], var, kind)) is not None:
                nothing = given == term(var, var, kind)
                return parts[1] if nothing else simple(replace(value, lhs=given, rhs=parts[1]))
        case Binary(op=op, lhs=lhs, rhs=rhs) if op in SUBTRACTS and kind is Reduction.SUM:
            if var not in reads(rhs) and (given := term(lhs, var, kind)) is not None:
                return replace(value, lhs=given)
        case Select(cond=cond, then=then, orelse=orelse) if var not in reads(cond):
            one, other = term(then, var, kind), term(orelse, var, kind)
            return None if one is None or other is None else simple(replace(value, then=one, orelse=other))
    return None
