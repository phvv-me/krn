"""Prints the statements of a tile-only kernel as CuTe DSL, one indented line per statement, for the thread's element.

A tile statement runs in every thread, at the thread's coordinates, so a tile store writes the thread's element and a
matrix product accumulates its reduction in a loop over the tile's inner axis. `pipelined` and `stages` on a loop are
scheduling hints that CuTe DSL does not take here, so they print as a plain `range` loop.
"""

from krn._internals.tile_dsl.statements import INDENT, Statements
from krn.compiler.ir import (
    Accumulate,
    Assign,
    Breakpoint,
    Consume,
    CopyComplete,
    CopyIssue,
    Effect,
    Expr,
    For,
    If,
    Raise,
    Release,
    Reraise,
    Stmt,
    Store,
    Sync,
    TileAssign,
    TileStore,
    Try,
    Var,
    tile_shape,
)

from .expressions import CuTeExpressions, array, as_dtype
from .refusal import Refusal


class CuTeStatements(Statements):
    """Prints statements at a depth. The loops in scope live on `expressions`, which read them for tile starts."""

    refusal = Refusal
    thread_level_statements = (
        Breakpoint,
        Effect,
        Raise,
        Reraise,
        Store,
        Sync,
        Try,
    )

    def __init__(self, expressions: CuTeExpressions, block_shape: tuple[int, ...]) -> None:
        self.expressions = expressions
        self.block_shape = block_shape

    def _statement(self, stmt: Stmt, depth: int) -> list[str]:
        pad = INDENT * depth
        expressions = self.expressions
        match stmt:
            case Assign(var=var, value=value):
                return [f"{pad}{var.name} = {expressions.render(value, ())}"]
            case TileAssign(var=var, value=value):
                return [f"{pad}{var.name} = {expressions.render(value, self._coords(value))}"]
            case TileStore(tensor=tensor, slices=slices, value=value):
                if tile_shape(slices) != self.block_shape:
                    shape, block = tile_shape(slices), self.block_shape
                    raise Refusal.unsupported(
                        f"a tile store of shape {shape} in a kernel whose block tile is {block}", stmt.span
                    )
                target = f"{array(tensor, stmt)}[{expressions.index(tensor, slices, expressions.home, stmt)}]"
                return [f"{pad}{target} = {expressions.render(value, expressions.home)}"]
            case Accumulate(acc=acc, lhs=lhs, rhs=rhs):
                return self._accumulate(stmt, acc, lhs, rhs, depth)
            case For(var=var, lo=lo, hi=hi, step=step, body=body):
                header = (
                    f"{pad}for {var.name} in range({expressions.render(lo, ())}, {expressions.render(hi, ())}, {step}):"
                )
                expressions.loops[var.name] = stmt
                lines = [header, *self.block(body, depth + 1)]
                del expressions.loops[var.name]
                return lines
            case If(cond=cond, then=then, orelse=orelse) if not cond.shape:
                lines = [f"{pad}if {expressions.render(cond, ())}:", *self.block(then, depth + 1)]
                return lines + ([f"{pad}else:", *self.block(orelse, depth + 1)] if orelse else [])
            case CopyIssue() | CopyComplete() | Consume() | Release():
                return []  # a copy prints nothing: its ring reads print as the plain loads of their tiles
            case _:
                raise self.refuse(stmt)

    def _accumulate(self, stmt: Accumulate, acc: Var, lhs: Expr, rhs: Expr, depth: int) -> list[str]:
        """acc += lhs @ rhs in float32: the thread's row of lhs times its column of rhs, summed over the reduction."""
        if len(self.expressions.home) != 2 or len(lhs.shape) != 2 or len(rhs.shape) != 2:
            raise Refusal.open(stmt)
        rows, cols = self.expressions.home
        reduce = f"_k{depth}"
        left = as_dtype(self.expressions.render(lhs, (rows, reduce)), lhs.dtype, acc.dtype, stmt)
        right = as_dtype(self.expressions.render(rhs, (reduce, cols)), rhs.dtype, acc.dtype, stmt)
        pad = INDENT * depth
        return [
            f"{pad}for {reduce} in range({lhs.shape[1]}):",
            f"{pad}{INDENT}{acc.name} = {acc.name} + ({left} * {right})",
        ]

    def _coords(self, value: Expr) -> tuple[str, ...]:
        """The coordinates a value is computed at: the thread's own for a tile, none for a scalar."""
        return self.expressions.home if value.shape else ()
