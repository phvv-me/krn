from collections.abc import Sequence
from dataclasses import replace
from functools import cached_property
from math import gcd

from .dtypes import I64, PY_INT, U1
from .ir import (
    Assign,
    Binary,
    Cast,
    Const,
    Dim,
    Expr,
    If,
    Intrinsic,
    Load,
    Math,
    Op,
    Param,
    Raise,
    Select,
    Stmt,
    Store,
    Truncate,
    Unary,
    Var,
)
from .space import nested

PURE = (Var, Const, Binary, Unary, Cast, Select, Param, Dim, Math)
ALL = (Op.AND, Op.LAND)
ANY = (Op.OR, Op.LOR)
POSITIVE = frozenset({"block.num_threads", "cluster.num_blocks", "warp.size"})
POSITIVE_AXES = ("block.dim.", "grid.dim.")

type Number = int | float | bool
type Reading = tuple[Expr, int]
type Equal = tuple[Expr, int, Number]
type Truth = tuple[Expr, int, bool]


class Guarded:
    """The straight-line statements that run before a check, read for the guard a kernel writes around an operation that
    can fail, as `divisor = where(b[i] == 0, 1, b[i])` before `a[i] // divisor`: `impossible` says a condition read
    after them can never hold, so its check is not emitted and the kernel cannot fail there.

    Time `t` is the state before statement `t`. A variable is its last assignment among the statements, read where
    that assignment stands, and two readings of one expression are one value when no statement between them assigns a
    variable it reads or, where it reads memory, does anything but assign scalars.

    `filled` names the entries the call keyed at 1 or more: an int argument or field by its path, and an array with no
    empty axis by its own, whose every extent is then 1 or more."""

    def __init__(self, statements: Sequence[Stmt], filled: frozenset[str]) -> None:
        self.statements = statements
        self.filled = filled

    def impossible(self, condition: Expr) -> bool:
        equal, false = self._known([(condition, len(self.statements), True)])
        clash = any(a != b and self._same((x, at), (y, to)) for x, at, a in equal for y, to, b in equal)
        below = any(type(n) is int and (least := self._least((x, at))) is not None and n < least for x, at, n in equal)
        return clash or below or any(self._holds(reading, equal) for reading in false)

    def _least(self, reading: Reading) -> int | None:
        """The least value an integer reading takes, or None when nothing bounds it.

        It is 1 for a count a launch keeps at 1 or more (the threads of a block, the blocks of a cluster, an extent of
        the grid) and for an entry or an array extent the call keyed so, a constant's own value, and what sums,
        products, differences by a constant and quotients by a positive constant of them give, with a count rounded up
        to a multiple of another (`(n + 16 - 1) // 16`, `(n + high - 1) // high`) at least 1. One bounded side bounds a
        maximum (`max(n, 1)` for any `n`), and any other selection needs both arms. Counts, and their
        products, stay far from their type's end, as the extents of a tensor in memory do, so arithmetic on them does
        not wrap."""
        expr, at = reading
        match expr:
            case Binary(
                op=Op.DIV,
                lhs=Binary(
                    op=Op.SUB | Op.WSUB, lhs=Binary(op=Op.ADD | Op.WADD, lhs=count, rhs=step), rhs=Const(value=1)
                ),
                rhs=by,
            ) if step == by and min(self._least((count, at)) or 0, self._least((by, at)) or 0) >= 1:
                return 1
            case Var(name=name) if (found := self._assigned(name, at)) is not None:
                return self._least(found)
            case Intrinsic(name=name, args=()) if name in POSITIVE or name.startswith(POSITIVE_AXES):
                return 1
            case Param(path=path) if ".".join(path) in self.filled:
                return 1
            case Dim(tensor=tensor) if ".".join(tensor.path) in self.filled:
                return 1
            case Const(value=int() as number) if not isinstance(number, bool):
                return number
            case Binary(op=Op.ADD | Op.WADD, lhs=lhs, rhs=rhs):
                left, right = self._least((lhs, at)), self._least((rhs, at))
                return None if left is None or right is None else left + right
            case Binary(op=Op.MUL | Op.WMUL, lhs=lhs, rhs=rhs):
                left, right = self._least((lhs, at)), self._least((rhs, at))
                return None if left is None or right is None or min(left, right) < 0 else left * right
            case Select(cond=cond, then=then, orelse=orelse):
                found = [least for arm in (then, orelse) if (least := self._least((arm, at))) is not None]
                if isinstance(cond, Binary) and cond.op is Op.GT and (cond.lhs, cond.rhs) == (then, orelse):
                    return max(found, default=None)
                return min(found) if len(found) == 2 else None
            case Binary(op=Op.SUB | Op.WSUB, lhs=lhs, rhs=Const(value=int() as number)):
                return None if (least := self._least((lhs, at))) is None else least - number
            case Binary(op=Op.DIV, lhs=lhs, rhs=Const(value=int() as by)) if by > 0:
                return None if (least := self._least((lhs, at))) is None or least < 0 else least // by
            case Truncate(operand=operand) if operand.dtype == PY_INT and expr.dtype == I64:
                return self._least((operand, at))
            case Cast(operand=operand) if not isinstance(expr, Truncate):
                return self._least((operand, at))
        return None

    def _divisor(self, reading: Reading) -> int:
        """A constant every value of an integer reading is a multiple of, 0 for the constant 0: the constant itself,
        the product of its factors' divisors, the greatest common divisor of its terms'."""
        expr, at = reading
        match expr:
            case Var(name=name) if (found := self._assigned(name, at)) is not None:
                return self._divisor(found)
            case Const(value=int() as number):
                return abs(number)
            case Binary(op=Op.MUL | Op.WMUL, lhs=lhs, rhs=rhs):
                return self._divisor((lhs, at)) * self._divisor((rhs, at))
            case Binary(op=Op.ADD | Op.WADD | Op.SUB | Op.WSUB, lhs=lhs, rhs=rhs):
                return gcd(self._divisor((lhs, at)), self._divisor((rhs, at)))
            case Cast(operand=operand) if not isinstance(expr, Truncate):
                return self._divisor((operand, at))
        return 1

    def _known(self, truths: list[Truth]) -> tuple[list[Equal], list[Reading]]:
        """What the truths give: the readings that equal a constant, and the conditions that are false and are not
        taken apart further (a comparison, a conjunction)."""
        equal: list[Equal] = []
        false: list[Reading] = []
        while truths:
            expr, at, holds = truths.pop()
            match expr:
                case Var(name=name) if (found := self._assigned(name, at)) is not None:
                    truths.append((*found, holds))
                case Unary(op=Op.NOT, operand=operand):
                    truths.append((operand, at, not holds))
                case Binary(op=op, lhs=lhs, rhs=rhs) if expr.type == U1 and op in (ALL if holds else ANY):
                    truths += [(lhs, at, holds), (rhs, at, holds)]
                case Binary(op=Op.EQ | Op.NE as op) if holds is (op is Op.EQ) and (pair := _constant(expr)) is not None:
                    self._settle((pair[0], at), pair[1], equal, truths)
                case Binary(op=Op.NE) if holds:
                    false.append((replace(expr, op=Op.EQ), at))
                case _ if not holds:
                    false.append((expr, at))
        return equal, false

    def _settle(self, reading: Reading, number: Number, equal: list[Equal], truths: list[Truth]) -> None:
        """Record that `reading` equals `number`, with what it is assigned from and the arm a selection must then take,
        whose condition becomes a truth."""
        expr, at = reading
        equal.append((expr, at, number))
        match expr:
            case Var(name=name) if (found := self._assigned(name, at)) is not None:
                self._settle(found, number, equal, truths)
            case Select(cond=cond, then=Const(value=other), orelse=orelse) if other != number:
                truths.append((cond, at, False))
                self._settle((orelse, at), number, equal, truths)
            case Select(cond=cond, then=then, orelse=Const(value=other)) if other != number:
                truths.append((cond, at, True))
                self._settle((then, at), number, equal, truths)

    def _holds(self, reading: Reading, equal: list[Equal]) -> bool:
        """Whether the condition `reading` follows from the readings known to equal constants."""
        expr, at = reading
        match expr:
            case Var(name=name) if (found := self._assigned(name, at)) is not None:
                return self._holds(found, equal)
            case Binary(op=op, lhs=lhs, rhs=rhs) if expr.type == U1 and op in ALL:
                return self._holds((lhs, at), equal) and self._holds((rhs, at), equal)
            case Binary(op=op, lhs=lhs, rhs=rhs) if expr.type == U1 and op in ANY:
                return self._holds((lhs, at), equal) or self._holds((rhs, at), equal)
            case Binary(op=Op.EQ, lhs=Binary(op=Op.MOD, lhs=value, rhs=Const(value=int() as m)), rhs=Const(value=0)):
                return m > 0 and m & (m - 1) == 0 and self._divisor((value, at)) % m == 0
            case Binary(op=Op.EQ | Op.NE as op) if (pair := _constant(expr)) is not None:
                held, wanted = (pair[0], at), op is Op.EQ
                return any((number == pair[1]) is wanted and self._same(held, (x, to)) for x, to, number in equal)
        return False

    def _same(self, one: Reading, other: Reading) -> bool:
        """Whether two readings are one value: the same expression, with nothing between them that changes it."""
        (x, at), (y, to) = one, other
        if x != y:
            return False
        names = {node.name for node in nested(x) if isinstance(node, Var)}
        memory = not all(isinstance(node, PURE) for node in nested(x))
        return not any(
            (written := self._writes[i]) is None or names & written or (memory and self._changes[i])
            for i in range(min(at, to), max(at, to))
        )

    def _assigned(self, name: str, at: int) -> Reading | None:
        """What the variable `name` holds at `at`, read where it was assigned: the last statement before `at` that
        writes it, when that is a plain assignment among the statements and not one inside a branch."""
        for i in range(at - 1, -1, -1):
            if (written := self._writes[i]) is None or name in written:
                statement = self.statements[i]
                return (statement.value, i) if isinstance(statement, Assign) else None
        return None

    @cached_property
    def _writes(self) -> list[frozenset[str] | None]:
        """The scalar variables each statement assigns, those of its branches included; None for a statement that
        may assign any, such as a loop."""
        return [_written(statement) for statement in self.statements]

    @cached_property
    def _changes(self) -> list[bool]:
        """Whether each statement does anything but assign scalars and raise: a store, a loop, an effect."""
        return [not _assigns_only(statement) for statement in self.statements]


def _constant(comparison: Binary) -> tuple[Expr, Number] | None:
    """The operand a comparison holds against a constant, and the constant."""
    match comparison:
        case Binary(lhs=lhs, rhs=Const(value=number)) | Binary(lhs=Const(value=number), rhs=lhs):
            return lhs, number
    return None


def _written(statement: Stmt) -> frozenset[str] | None:
    match statement:
        case Assign(var=var):
            return frozenset({var.name})
        case Raise() | Store():
            return frozenset()
        case If(then=then, orelse=orelse):
            found = [_written(inner) for inner in (*then, *orelse)]
            return None if None in found else frozenset().union(*filter(None, found))
    return None


def _assigns_only(statement: Stmt) -> bool:
    match statement:
        case Assign(value=value):
            return all(isinstance(node, (*PURE, Load)) for node in nested(value))
        case Raise():
            return True
        case If(then=then, orelse=orelse):
            return all(_assigns_only(inner) for inner in (*then, *orelse))
    return False
