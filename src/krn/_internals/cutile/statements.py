"""Prints the statements of a tile-only kernel as cuTile Python, one indented line per statement.

`pipelined` and `stages` on a loop are scheduling hints: cuTile infers the latency of each load itself, so they print
as a plain `range` loop.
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
)

from .expressions import CuTileExpressions
from .refusal import Refusal


class CuTileStatements(Statements):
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

    def __init__(self, expressions: CuTileExpressions) -> None:
        self.expressions = expressions

    def _statement(self, stmt: Stmt, depth: int) -> list[str]:
        pad = INDENT * depth
        match stmt:
            case Assign(var=var, value=value) | TileAssign(var=var, value=value):
                return [f"{pad}{var.name} = {self.expressions.render(value)}"]
            case TileStore(tensor=tensor, slices=slices, value=value):
                return [f"{pad}{self.expressions.store(tensor, slices, value, stmt)}"]
            case Accumulate(acc=acc, lhs=lhs, rhs=rhs):
                product = f"ct.mma({self.expressions.render(lhs)}, {self.expressions.render(rhs)}, {acc.name})"
                return [f"{pad}{acc.name} = {product}"]
            case CopyIssue() | CopyComplete() | Consume() | Release():
                return []  # a copy prints nothing: its ring reads print as the plain loads of their tiles
            case For(var=var, lo=lo, hi=hi, step=step, body=body):
                start, stop = self.expressions.render(lo), self.expressions.render(hi)
                self.expressions.loops[var.name] = stmt
                lines = [f"{pad}for {var.name} in range({start}, {stop}, {step}):", *self.block(body, depth + 1)]
                del self.expressions.loops[var.name]
                return lines
            case If(cond=cond, then=then, orelse=orelse) if not cond.shape:
                lines = [f"{pad}if {self.expressions.render(cond)}:", *self.block(then, depth + 1)]
                return lines + ([f"{pad}else:", *self.block(orelse, depth + 1)] if orelse else [])
            case _:
                raise self.refuse(stmt)
