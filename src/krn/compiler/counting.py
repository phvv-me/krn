from collections.abc import Sequence
from functools import reduce

from .._internals.dataclass import value
from ..errors import Span
from .dtypes import I64, U1
from .ir import Assign, Binary, Const, Expr, Op, Select, Var

TESTS = frozenset({Op.EQ, Op.GE, Op.LAND, Op.LT, Op.NE})


@value
class Counting:
    """Arithmetic over the i64 numbers that the compiler's own loops count with, at one place."""

    span: Span

    def least(self, first: Expr, second: Expr) -> Expr:
        """The smaller of two numbers."""
        return Select(I64, self.of(Op.LT, first, second), first, second, span=self.span)

    def number(self, value: Expr | int) -> Expr:
        return Const(I64, value, span=self.span) if isinstance(value, int) else value

    def of(self, op: Op, lhs: Expr | int, rhs: Expr | int) -> Expr:
        return Binary(U1 if op in TESTS else I64, op, self.number(lhs), self.number(rhs), span=self.span)

    def parts(self, flat: Expr, counts: Sequence[Expr]) -> list[Expr]:
        """The index along each count of a row-major flat index: the last count varies fastest."""
        parts: list[Expr] = []
        for position, count in enumerate(counts):
            inner = counts[position + 1 :]
            quotient = self.of(Op.DIV, flat, self.product(inner)) if inner else flat
            parts.append(quotient if position == 0 else self.of(Op.MOD, quotient, count))
        return parts

    def product(self, factors: Sequence[Expr]) -> Expr:
        """The product of the factors, left to right, wrapping as `*` does."""
        return reduce(lambda lhs, rhs: self.of(Op.MUL, lhs, rhs), factors)

    def set(self, var: Var, value: Expr) -> Assign:
        return Assign(var, value, span=self.span)
