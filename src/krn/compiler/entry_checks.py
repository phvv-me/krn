from collections.abc import Mapping, Sequence
from dataclasses import replace

from ..exceptions import ErrorEvent, ProgramErrors, refused
from .dtypes import I32, I64, PY_INT
from .ir import Assign, Binary, Cast, Const, Dim, EntryCheck, Expr, If, Kernel, Op, Param, Raise, Select, Stmt, Unary
from .space import Operand, closed, evaluate, single_assignments

ARITHMETIC = (Op.ADD, Op.DIV, Op.MOD, Op.MUL, Op.SUB)
COMPARISONS = (Op.EQ, Op.GE, Op.GT, Op.LAND, Op.LE, Op.LOR, Op.LT, Op.NE)
SIGNED = (I32, I64, PY_INT)


def _is_known(value: Expr) -> bool:
    """Whether the host finds the value a thread would: of lengths, integer arguments and comparisons."""
    match value:
        case Param(type=kind):
            return kind in SIGNED
        case Cast(type=kind, operand=inner):
            return kind in SIGNED and _is_known(inner)
        case Unary(op=Op.NOT, operand=inner):
            return _is_known(inner)
        case Binary(op=op, lhs=left, rhs=right) if op in COMPARISONS:
            return _is_known(left) and _is_known(right)
    return _is_length(value)


def _is_length(value: Expr) -> bool:
    """Whether `value` is a length, an integer, or arithmetic or a choice on these, which no device wraps."""
    match value:
        case Select(cond=cond, then=then, orelse=orelse):
            return _is_known(cond) and _is_length(then) and _is_length(orelse)
        case Const(value=int()) | Dim():
            return True
        case Binary(op=op, lhs=left, rhs=right):
            return op in ARITHMETIC and _is_length(left) and _is_length(right)
    return False


def leading_checks(
    body: Sequence[Stmt], errors: ProgramErrors | None
) -> tuple[tuple[EntryCheck, ...], tuple[Stmt, ...]]:
    """The checks at the start of `body` that the host can make before a launch, and the statements left.

    Only names may be given values before them, so that no thread has stored anything where one fails."""
    checks: list[EntryCheck] = []
    kept: list[Stmt] = []
    named = single_assignments(tuple(body))
    for place, statement in enumerate(body):
        if isinstance(statement, Assign):
            kept.append(statement)
        elif errors is not None and (check := _host_check(statement, named, errors)) is not None:
            checks.append(check)
        else:
            return tuple(checks), (*kept, *body[place:])
    return tuple(checks), tuple(kept)


def _host_check(statement: Stmt, named: Mapping[str, Expr], errors: ProgramErrors) -> EntryCheck | None:
    """The check that `statement` makes with what the host knows, None for any other statement."""
    match statement:
        case If(cond=cond, then=(*given, Raise() as raised), orelse=()):
            held = {**named, **{each.var.name: each.value for each in given if isinstance(each, Assign)}}
            test, *values = (closed(each, held) for each in (cond, *raised.values))
            if all(isinstance(each, Assign) for each in given) and all(map(_is_known, (test, *values))):
                return EntryCheck(test, replace(raised, values=tuple(values)), errors)
    return None


def checked[Value: Operand](kernel: Kernel, arguments: Mapping[str, Value]) -> Mapping[str, Value]:
    """`arguments`, where they pass the checks at the start of `kernel`; the first to fail raises."""
    for check in kernel.checks:
        if evaluate(check.cond, arguments):
            site = check.raised.site
            values = tuple(evaluate(each, arguments) for each in check.raised.values)
            raise refused(
                check.errors.classes, ErrorEvent(site=site, class_id=site.class_id, block=0, thread=0, values=values)
            )
    return arguments
