"""A loop `for i, j in items(n, m)` as the statements that each thread of a launch runs."""

import ast
from collections.abc import Sequence
from functools import reduce
from typing import TYPE_CHECKING

from .._internals.dataclass import value
from ..errors import Span
from ..runtime.settings import current_settings
from .dtypes import I64, PY_INT, U1
from .exceptions import NeedsConstant
from .ir import Assign, Binary, Const, Dim, Expr, For, If, Op, Raise, Select, Stmt, Unary, Var, While
from .space import ITEM_GRID, reads_apart
from .syntax import name_read
from .validity import walk

if TYPE_CHECKING:
    from .builder.loops import Loops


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


FLAT_INDEX = "items()"


class ItemsLoop:
    """A loop over items, whose passes the threads share: each starts at its own and steps over the others'.

    ops: the arithmetic of the loop's own numbers.
    count: the passes together, and `sized` the passes along each axis, all as i64.
    index: the number of a pass, which is what the name of a loop with one count holds.
    keep: what holds until a `break`, None in a loop without one.
    leaves: whether a pass may end early.
    limit: where a thread that walks consecutive passes ends, None where it steps over the others'.
    names: what each axis is called in a loop of several counts.
    tiled: whether a pass holds a tile."""

    def __init__(self, owner: Loops, node: ast.For, call: ast.Call, names: Sequence[str]) -> None:
        self.owner, self.node, self.call = owner, node, call
        self.ops, self.counts = Counting(span=owner.module.span(node)), [owner.expr(given) for given in call.args]
        for given, count in zip(call.args, self.counts, strict=True):
            if not (count.dtype.is_int or count.dtype == PY_INT):
                raise owner.error(given, f"`items(n)` needs an integer count, got {count.type}")
        self.sized = [self._from_zero(count) for count in self.counts]
        self.count, several = self.ops.product(self.sized), len(names) > 1
        self.index = owner.declare(FLAT_INDEX if several else names[0], I64, node)
        self.names = [owner.declare(name, I64, node) for name in names if several]
        self.stride = self._local("stride")
        self.gridded = several and owner.target.grid_items
        self.limit: Var | None = None
        self.keep: Expr | None = None
        self.leaves = self.tiled = False

    def _body(self, source: Sequence[ast.stmt], test: Expr) -> tuple[Stmt, ...]:
        """The statements of a pass, which runs where `test` holds."""
        owner = self.owner
        outer = owner.owned, owner.row_lengths, owner.tiled
        owner.owned |= {self.index.name, *(var.name for var in self.names)}
        owner.row_lengths, owner.tiled, outside = [], False, frozenset(owner.locals)
        with owner.under(test), owner.loop_body():
            body = owner.whole_rows(owner.block(source), outside)
        self.tiled, lengths = owner.tiled, owner.row_lengths
        owner.owned, owner.row_lengths, owner.tiled = outer[0], outer[1], self.tiled or outer[2]
        if self.tiled and lengths:
            message = (
                f"a loop in a row of tiles runs to the length of `{lengths[0]}`, a capture-time constant only where "
                "the launch supplies it from the array, and none did. Instead: write the bound as an int argument n"
            )
            raise NeedsConstant(owner.error(self.node, message), tuple(lengths))
        return body

    def _check(self, statement: Stmt) -> tuple[If, Binary] | None:
        """A generated check of the pass against a length that no pass changes: `index >= length`."""
        match statement:
            case If(
                cond=Binary(op=Op.LOR, rhs=Binary(op=Op.GE, lhs=lhs, rhs=Dim() | Const()) as beyond),
                then=(Raise(generated=True),),
                orelse=(),
            ) if lhs == self.index:
                return statement, beyond
        return None

    def _coordinate(self, path: str) -> Expr:
        """A number of the launch or of the thread in it."""
        return self.owner.convert(I64, self.owner.intrinsic(path, [], self.call), self.call)

    def _cut(self, limit: Var, body: tuple[Stmt, ...]) -> tuple[tuple[Stmt, ...], tuple[Stmt, ...]]:
        """`body` without its checks of the pass, and those checks as they stand after the loop."""
        found = [check for statement in body if (check := self._check(statement)) is not None]
        if not found:
            return body, ()
        full, tails = self._local("full", limit), list[Stmt]()
        for failing, beyond in found:
            extent = self.owner.coerce(beyond.rhs, I64, self.node)
            self.owner.out.append(self.ops.set(limit, self.ops.least(limit, extent)))
            missed = self.ops.of(Op.LAND, self.ops.of(Op.LT, self.index, full), beyond)
            tails.append(If(missed, failing.then, (), span=failing.span))
        taken = [failing for failing, _ in found]
        return tuple(statement for statement in body if statement not in taken), tuple(tails)

    def _digits(self, pace: Expr) -> tuple[tuple[Stmt, ...], tuple[Stmt, ...]]:
        """What sets the names at the first pass of a thread, and what moves them on after each.

        The digits of `pace` in the mixed radix of the counts are found once, then added from the last count with a
        carry: an add, a compare and a select a count."""
        ops, digits = self.ops, [self._local(f"{name.name}.step") for name in self.names]
        places = zip(self.names, ops.parts(self.index, self.sized), strict=True)
        steps = zip(digits, ops.parts(pace, self.sized), strict=True)
        start = tuple(ops.set(var, part) for var, part in (*places, *steps))
        moves, carry = list[Stmt](), ops.number(0)
        for name, digit, count in reversed([*zip(self.names, digits, self.sized, strict=True)][1:]):
            moved = self._local(f"{name.name}.moved")
            over = ops.of(Op.GE, moved, count)
            moves.append(ops.set(moved, ops.of(Op.WADD, ops.of(Op.WADD, name, digit), carry)))
            moves.append(ops.set(name, Select(I64, over, ops.of(Op.WSUB, moved, count), moved, span=ops.span)))
            carry = Select(I64, over, ops.number(1), ops.number(0), span=ops.span)
        first = ops.of(Op.WADD, ops.of(Op.WADD, self.names[0], digits[0]), carry)
        return start, (*moves, ops.set(self.names[0], first))

    def _first_on_grid(self, row: Var, col: Var, limit: Var, run: int) -> tuple[list[Var], list[Stmt]]:
        """The names of the axes before the last, and what sets them and the first and last column."""
        ops, (*leading, cols) = self.ops, self.sized
        block = ops.of(Op.WMUL, self._coordinate("block.index.x"), self._coordinate("block.num_threads"))
        thread = ops.of(Op.WADD, block, self._coordinate("block.thread_rank"))
        start: list[Stmt] = [
            ops.set(row, self._coordinate("block.index.y")),
            ops.set(col, ops.of(Op.WMUL, thread, run)),
            ops.set(limit, ops.least(ops.of(Op.WADD, col, run), cols)),
        ]
        if len(leading) == 1:
            return [row], start
        held = [self.owner.declare(f"{ITEM_GRID}.{name.name}", I64, self.call) for name in self.names[:-1]]
        return held, [*start, *(ops.set(name, part) for name, part in zip(held, ops.parts(row, leading), strict=True))]

    def _fits(self, run: int) -> Expr:
        """Whether the launch gives each row of the loop its own row of blocks, `run` columns to a thread."""
        ops, (*leading, cols) = self.ops, self.sized
        rows = ops.of(Op.EQ, self._coordinate("grid.dim.y"), ops.product(leading))
        flat = ops.of(Op.EQ, self._coordinate("grid.dim.z"), 1)
        threads = ops.of(Op.WMUL, self._coordinate("grid.dim.x"), self._coordinate("block.num_threads"))
        return ops.of(Op.LAND, ops.of(Op.LAND, rows, flat), ops.of(Op.GE, ops.of(Op.WMUL, threads, run), cols))

    def _from_zero(self, count: Expr) -> Expr:
        """A count as an i64, and 0 for one that a launch may bring below it, which makes no pass."""
        sized = self.owner.coerce(count, I64, self.node)
        if self.owner.is_count(count):
            return sized
        return Select(I64, self.ops.of(Op.LT, sized, 0), self.ops.number(0), sized, span=self.ops.span)

    def _kept(self, *moves: Stmt) -> tuple[Stmt, ...]:
        """`moves`, which a `break` keeps from running."""
        return moves if self.keep is None else (If(self.keep, moves, (), span=self.ops.span),)

    def _local(self, name: str, value: Expr | None = None) -> Var:
        """A new local of the loop, which starts at `value`."""
        var = self.owner.declare(f"{self.index.name}.{name}", I64, self.node)
        if value is not None:
            self.owner.out.append(self.ops.set(var, value))
        return var

    def _on_grid(self, body: tuple[Stmt, ...], run: int, divided: tuple[Stmt, ...]) -> Stmt:
        """The passes with their names read off the grid where the launch has a row of blocks for each row.

        Elsewhere they are `divided`, which a GPU does in software."""
        ops, owner = self.ops, self.owner
        row, col, limit = (owner.declare(f"{ITEM_GRID}.{name}", I64, self.call) for name in ("row", "col", "limit"))
        on_grid = owner.declare(ITEM_GRID, U1, self.call)
        owner.out.append(ops.set(on_grid, self._fits(run)))
        rows, start = self._first_on_grid(row, col, limit, run)
        named = [ops.set(name, part) for name, part in zip(self.names, (*rows, col), strict=True)]
        if any(isinstance(statement, Raise) for statement in walk(body)):
            named.append(ops.set(self.index, ops.of(Op.WADD, ops.of(Op.WMUL, row, self.sized[-1]), col)))
        step = self._kept(ops.set(col, ops.of(Op.WADD, col, 1)))
        columns = self._over(self._until_break(ops.of(Op.LT, col, limit)), (*named, *body, *step))
        return If(on_grid, (*start, columns), divided, span=ops.span)

    def _over(self, test: Expr, body: tuple[Stmt, ...]) -> While:
        return While(test, body, span=self.ops.span, items=self.index)

    def _run(self, *, apart: bool) -> int:
        """The columns that one thread of a grid walks: the setting or the target's.

        apart: whether each pass reads lines of its own, which gives it a thread of its own. A run of 4 columns read
        each cache line of a strided axis 4 times: a sum of 1,000 by 100 by 1,000 float32 values along the middle took
        2,362 us against 497 on an M5 Ultra, and 6,450 against 1,921 on an M4 Pro (2026-12-23)."""
        return current_settings().schedule.unroll or (1 if apart else self.owner.target.item_run)

    def _source(self) -> Sequence[ast.stmt]:
        """The statements of a pass, whose `break` and `continue` set flags."""
        leaving = self.owner.leaving(self.node, None)
        if leaving is None:
            return self.node.body
        self.leaves = True
        if leaving.breaks:
            self.keep = Unary(U1, Op.NOT, self.owner.expr(name_read(leaving.stop)), span=self.ops.span)
        return leaving.body(self.node.body, self.node)

    def _start(self) -> Expr:
        """Set the first pass of a thread, and give what holds while passes are left to it."""
        ops, out = self.ops, self.owner.out
        out.append(ops.set(self.index, self._coordinate("grid.thread_rank")))
        out.append(ops.set(self.stride, self._coordinate("grid.num_threads")))
        if self.owner.target.contiguous_items and not self.gridded:
            run, self.limit = self._local("run"), self._local("limit")
            spread = ops.of(Op.WADD, self.count, ops.of(Op.WSUB, self.stride, 1))
            out.append(ops.set(run, ops.of(Op.DIV, spread, self.stride)))
            out.append(ops.set(self.index, ops.of(Op.WMUL, self.index, run)))
            out.append(ops.set(self.limit, ops.least(ops.of(Op.WADD, self.index, run), self.count)))
        within = ops.of(Op.LT, self.index, self.count if self.limit is None else self.limit)
        self.owner.item_bounds.append(within)
        return within

    def _until_break(self, test: Expr) -> Expr:
        return test if self.keep is None else self.ops.of(Op.LAND, self.keep, test)

    def _walked(self, test: Expr, body: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
        """The passes of a thread, each with its names divided out of its number.

        Where a pass holds no loop, a thread of 3 passes or more carries the names from one to the next instead: a GPU
        runs 64-bit divisions and remainders in software."""
        ops, pace = self.ops, self.stride if self.limit is None else self.ops.number(1)
        flat = not self.tiled and not any(isinstance(statement, For | While) for statement in walk(body))
        start, moves = self._digits(pace) if self.names and flat else ((), ())
        body, after = (body, ()) if self.limit is None or self.leaves else self._cut(self.limit, body)
        named = [ops.set(name, part) for name, part in zip(self.names, ops.parts(self.index, self.sized), strict=False)]
        advance = ops.set(self.index, ops.of(Op.WADD, self.index, pace))
        divided = self._over(test, (*named, *body, *self._kept(advance)))
        if not moves:
            return divided, *after
        carried = *start, self._over(test, (*body, *self._kept(advance, *moves)))
        several = ops.of(Op.LT, ops.of(Op.WMUL, self.stride, 2), self.count)
        return *(carried if self.limit is not None else (If(several, carried, (divided,), span=ops.span),)), *after

    def emit(self) -> None:
        """Capture the loop into the statements of its owner."""
        owner = self.owner
        axes = tuple(zip(self.names, self.counts, strict=False))
        owner.item_loops.append((self.count if axes else self.counts[0], self.index, axes))
        within, source = self._start(), self._source()
        test = self._until_break(within)
        body = self._body(source, test)
        apart = reads_apart(body, self.index, self.names, owner.entry_names)
        run = self._run(apart=apart) if self.gridded else 1
        grid = (self.ops.product(self.sized[:-1]), self.sized[-1]) if self.gridded else ()
        owner.item_grids.append((grid, run, apart))
        passes = self._walked(test, body)
        owner.out.extend((self._on_grid(body, run, passes),) if self.gridded else passes)
