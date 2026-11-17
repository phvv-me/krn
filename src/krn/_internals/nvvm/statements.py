"""Prints the statements of a kernel body as basic blocks: assignments to scalar locals, and the `if`, `while` and `for`
that branch between them, with the raises, stores and tile stores of a kernel that can fail. A statement outside
that set is refused with the item that prints it.
"""

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext

from krn.compiler.dtypes import I64, PY_INT, Dtype, Kind
from krn.compiler.ir import (
    Accumulate,
    Assign,
    Breakpoint,
    Const,
    Consume,
    CopyComplete,
    CopyIssue,
    Effect,
    Expr,
    For,
    If,
    Print,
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
    While,
)
from krn.compiler.matrix import Products
from krn.errors import TargetError
from krn.exceptions.table import ErrorClassTable
from krn.facts.targets import Target

from .failure import Failure
from .function import Function
from .llvm_type import TARGET, ScalarType
from .pipeline import CopyRing, Ring
from .printing import printing_for
from .regions import Regions
from .scalars import Scalars
from .shared_arrays import SharedArrays
from .tiles import Tiles

NODE_OPEN = "the NVVM printer lowers this statement in a later item (#nvvm-memory or #nvvm-collectives)"
TILE_OPEN = "tile variables print with #nvvm-memory and #nvvm-tiles"
ONE_STAGE = "a copy ring of one stage has no copy in flight during the compute, so it is no pipeline"
ONE_STAGE_INSTEAD = "use stages=2 or more, or drop stages= to print the loop plainly"
COPY_MARKERS = (CopyIssue, CopyComplete, Consume, Release)  # the statements the ring's loop prints itself
COMPOUND = (If, While, For, Try)  # the statements with a join after them, which no statement of the body owns
DEBUG_TRAP = "llvm.debugtrap"  # LLVM's trap, which the NVPTX backend lowers to `brkpt`, a stop for an attached debugger
COUNTER_TYPE = "i64"  # the trip counter of a range loop, wide enough that no bound within one step of a type wraps
LOOP_COMPARE = {
    (Kind.SINT, True): "slt",
    (Kind.SINT, False): "sgt",
    (Kind.PY_INT, True): "slt",  # a Python int is an i64, so its loop counts signed
    (Kind.PY_INT, False): "sgt",
    (Kind.UINT, True): "ult",
    (Kind.UINT, False): "ugt",
}


class Statements:
    """Prints statements into one function. Each construct leaves the block it opens as the open one, so every branch
    ends the block that holds it. `failure` is the failure state of a kernel that can fail, None for one that cannot,
    and `classes` is the error class table of such a kernel, which its handlers match against."""

    def __init__(
        self,
        function: Function,
        failure: Failure | None,
        lanes: int,
        target: Target,
        classes: ErrorClassTable | None = None,
        shared: SharedArrays | None = None,
        distributed: frozenset[str] = frozenset(),
        masked: frozenset[str] = frozenset(),
        *,
        products: Products,
    ) -> None:
        self.function = function
        self.failure = failure
        self.classes = classes
        self.shared = SharedArrays(function.dialect) if shared is None else shared
        self.scalars = Scalars(function, target, lanes, failure, self.shared)
        self.tiles = Tiles(
            function,
            self.scalars,
            lanes,
            failure,
            target.shared_bytes - self.shared.total,
            distributed,
            masked,
            target=target,
            products=products,
        )
        self.scalars.fragment_reads = self.tiles.fragment_read
        self.printing = printing_for(function, self.scalars)
        self.indices: list[Var] = []  # the index variables of the `items` loops around the statement, innermost last
        self.regions = Regions(self)

    def run(self, body: tuple[Stmt, ...]) -> None:
        for stmt in body:
            self._statement(stmt)

    def _statement(self, stmt: Stmt) -> None:
        with self.function.located(stmt.span):
            self._lower(stmt)

    def _lower(self, stmt: Stmt) -> None:
        match stmt:
            case Assign(var=var, value=value):
                self._assign(var, value)
            case If(cond=cond, then=then, orelse=orelse):
                self._if(cond, then, orelse)
            case While(cond=cond, body=body, items=items):
                self._while(cond, body, items)
            case For(pipelined=True, stages=stages) if stages:
                self._staged_for(stmt)
            case For():
                self._for(stmt)
            case Store():
                self._store(stmt)
            case TileAssign():
                self.tiles.assign(stmt)
            case Accumulate():
                self.tiles.accumulate(stmt)
            case TileStore():
                self.tiles.store(stmt, self._unless_failed)
            case Raise():
                self.regions.raise_(stmt)
            case Try():
                self.regions.try_(stmt)
            case Reraise():
                self.regions.reraise(stmt)
            case Print():
                self._print(stmt)
            case Sync():
                self.function.barrier()
            case Effect(value=value):
                self.scalars.value(value)
            case Breakpoint():
                self.function.call(DEBUG_TRAP, "void", ())  # its !dbg is this statement's line, where it stops
            case _:
                raise TargetError(
                    type(stmt).__name__,
                    TARGET,
                    NODE_OPEN,
                    "write the statement as plain assignments and loops, which this target lowers",
                    span=stmt.span,
                )

    def _labels(self, *prefixes: str) -> tuple[str, ...]:
        return tuple(self.function.label(prefix) for prefix in prefixes)

    def _declare(self, var: Var) -> str:
        """Declares the scalar local of `var` and returns its LLVM type."""
        if not isinstance(var.type, Dtype):
            raise TargetError(
                f"the tile variable {var.name}",
                TARGET,
                TILE_OPEN,
                "keep the tile in a local value or a tensor slice, which this target lowers",
                span=var.span,
            )
        llvm_type = ScalarType.of(var.type, var.span)
        self.function.local(var.name, llvm_type)
        self.function.variable(var.name, var.type, var.span)
        return llvm_type

    def _assign(self, var: Var, value: Expr) -> None:
        self._declare(var)
        self.function.store(var.name, self.scalars.value(value))

    def _store(self, stmt: Store) -> None:
        """The indices and the value are computed in every lane, since the value may hold a collective; only the write
        is suppressed in a failed lane."""
        cells = tuple(self.scalars.memory.index(e) for e in stmt.index)
        operand = self.scalars.value(stmt.value)
        self._unless_failed(lambda: self.scalars.memory.write(stmt.tensor, cells, operand, stmt.span))

    def _print(self, stmt: Print) -> None:
        """The values are computed in every lane, since they may hold a collective; only the call is suppressed in a
        lane that has failed, as a store is, since a failed lane ends before it prints again."""
        printed = self.printing.prepare(stmt)
        self._unless_failed(lambda: self.printing.call(printed))

    def _unless_failed(self, write: Callable[[], None]) -> None:
        if self.failure is None:
            write()
        else:
            self.failure.skip_if_failed(write)

    def _if(self, cond: Expr, then: tuple[Stmt, ...], orelse: tuple[Stmt, ...]) -> None:
        test = self.scalars.value(cond)
        taken, other, end = self._labels("if.then", "if.else", "if.end")
        self.function.emit(f"br i1 {test}, label %{taken}, label %{other}")
        self._arm(taken, then, end)
        self._arm(other, orelse, end)
        self.function.open(end)

    def _while(self, cond: Expr, body: tuple[Stmt, ...], items: Var | None) -> None:
        head, inside, end = self._labels("while.head", "while.body", "while.end")
        self.function.emit(f"br label %{head}")
        self.function.open(head)
        test = self.scalars.value(cond)
        self.function.emit(f"br i1 {test}, label %{inside}, label %{end}")
        if items is not None:
            self.indices.append(items)
        self._arm(inside, body, head)
        if items is not None:
            self.indices.pop()
        self.function.open(end)

    def _for(self, loop: For) -> None:
        """`range(lo, hi, step)`: `lo` and `hi` are evaluated once before the loop, as Python's range does. The trip
        count runs on an i64 counter, so a `hi` within one step of a narrow variable's maximum still ends the loop, and
        each trip stores the counter's value, truncated to the variable's type, where the body reads it. A body that
        assigns the variable does not change the trips, as in Python. A `pipelined` loop without stages is this same
        loop, since no copy ring stages its body."""
        var = loop.var
        self._declare(var)
        counter = self.function.generated("count")
        self.function.local(counter, COUNTER_TYPE)
        self.function.store(counter, self._i64(loop.lo))
        bound = self._i64(loop.hi)
        stop = None
        if self.function.dialect.shared_arguments and not isinstance(loop.hi, Const):
            # a host thread resumes at a barrier inside the body and reaches the head from that phase, where a bound
            # computed before the loop does not dominate the test, so the head reloads it from a slot
            stop = self.function.generated("stop")
            self.function.local(stop, COUNTER_TYPE)
            self.function.store(stop, bound)
        head, inside, end = self._labels("for.head", "for.body", "for.end")
        self.function.emit(f"br label %{head}")
        self.function.open(head)
        compare = LOOP_COMPARE[var.dtype.kind, loop.step > 0]
        limit = bound if stop is None else self.function.load(stop)
        test = self.function.compute(f"icmp {compare} {COUNTER_TYPE} {self.function.load(counter)}, {limit}")
        self.function.emit(f"br i1 {test}, label %{inside}, label %{end}")
        self.function.open(inside)
        target = I64 if var.dtype == PY_INT else var.dtype
        self.function.store(var.name, self.scalars.truncate(I64, target, self.function.load(counter), var.span))
        self.run(loop.body)
        with self._last_line(loop.body):
            advanced = self.function.compute(f"add {COUNTER_TYPE} {self.function.load(counter)}, {loop.step}")
            self.function.store(counter, advanced)
        with self.closing(loop.body):
            self.function.emit(f"br label %{head}")
        self.function.open(end)

    def _staged_for(self, loop: For) -> None:
        """`pipelined(stages=S)` over a copy ring. Before the loop, the copies of the first S-1 iterations are issued,
        one group each. Each iteration waits until at most S-2 groups are in flight, so its own group has landed, and
        one barrier then publishes every lane's copies and orders the compute of the iteration before them. The copies
        of iteration k+S-1 go into the stage that iteration k-1 used, after that barrier, so no lane still reads it. A
        loop without copies prints plainly."""
        copies = tuple(stmt for stmt in loop.body if isinstance(stmt, CopyIssue))
        if not copies:
            self._for(loop)
            return
        if loop.stages < 2:
            raise TargetError("pipelined(stages=1)", TARGET, ONE_STAGE, ONE_STAGE_INSTEAD, span=loop.span)
        var = loop.var
        self._declare(var)
        ring = self.tiles.open_ring(copies, loop.stages)
        protocol = CopyRing(self.function, loop.stages)
        counter = self.function.generated("count")
        self.function.local(counter, COUNTER_TYPE)
        self.function.store(counter, self._i64(loop.lo))
        bound = self._i64(loop.hi)
        self.function.store(ring.slot, "0")
        for stage in range(loop.stages - 1):
            start = self.function.compute(f"add {COUNTER_TYPE} {self.function.load(counter)}, {stage * loop.step}")
            self._issue(loop, ring, copies, start, str(stage), bound)
        head, inside, end = self._labels("staged.head", "staged.body", "staged.end")
        self.function.emit(f"br label %{head}")
        self.function.open(head)
        protocol.wait()
        protocol.barrier()
        compare = LOOP_COMPARE[var.dtype.kind, True]
        test = self.function.compute(f"icmp {compare} {COUNTER_TYPE} {self.function.load(counter)}, {bound}")
        self.function.emit(f"br i1 {test}, label %{inside}, label %{end}")
        self.function.open(inside)
        ahead = self.function.compute(
            f"add {COUNTER_TYPE} {self.function.load(counter)}, {(loop.stages - 1) * loop.step}"
        )
        ahead_slot = self._advance(ring.slot, loop.stages, loop.stages - 1)
        self._issue(loop, ring, copies, ahead, ahead_slot, bound)
        target = I64 if var.dtype == PY_INT else var.dtype
        self.function.store(var.name, self.scalars.truncate(I64, target, self.function.load(counter), var.span))
        computed = _computed(loop.body)
        self.run(computed)
        with self._last_line(computed):
            advanced = self.function.compute(f"add {COUNTER_TYPE} {self.function.load(counter)}, {loop.step}")
            self.function.store(counter, advanced)
            self.function.store(ring.slot, self._advance(ring.slot, loop.stages, 1))
        with self.closing(computed):
            self.function.emit(f"br label %{head}")
        self.function.open(end)
        protocol.drain()

    def _advance(self, slot: str, stages: int, by: int) -> str:
        """The stage `by` iterations after the stage in the local `slot`, as an i64 operand."""
        shifted = self.function.compute(f"add i64 {self.function.load(slot)}, {by}")
        return self.function.compute(f"urem i64 {shifted}, {stages}")

    def _issue(self, loop: For, ring: Ring, copies: tuple[CopyIssue, ...], start: str, slot: str, bound: str) -> None:
        """Issues the copies of the iteration that starts at `start` into stage `slot`, if that iteration is inside the
        loop, and commits its group either way, so that every iteration owns exactly one group. The loop variable holds
        `start` while the copies read their slices, and the body's view of it is set after the issue."""
        taken, merged = self._labels("staged.issue", "staged.commit")
        compare = LOOP_COMPARE[loop.var.dtype.kind, True]
        inside = self.function.compute(f"icmp {compare} {COUNTER_TYPE} {start}, {bound}")
        self.function.emit(f"br i1 {inside}, label %{taken}, label %{merged}")
        self.function.open(taken)
        target = I64 if loop.var.dtype == PY_INT else loop.var.dtype
        self.function.store(loop.var.name, self.scalars.truncate(I64, target, start, loop.var.span))
        for copy in copies:
            with self.function.located(copy.span):
                self.tiles.copy(copy, ring, slot)
        with self.closing(copies):
            self.function.emit(f"br label %{merged}")
        self.function.open(merged)
        CopyRing(self.function, loop.stages).commit()

    def _i64(self, expr: Expr) -> str:
        """A range bound as an i64: a Python int already is one, and a narrower integer extends by its own
        signedness."""
        source = I64 if expr.dtype == PY_INT else expr.dtype
        return self.scalars.convert(source, I64, self.scalars.value(expr), expr.span)

    def _arm(self, label: str, body: tuple[Stmt, ...], end: str) -> None:
        self.function.open(label)
        self.run(body)
        with self.closing(body):
            self.function.emit(f"br label %{end}")

    def closing(self, body: tuple[Stmt, ...]) -> AbstractContextManager[None]:
        """The location of the branch that closes `body`, an arm, a loop body or a try body. It takes the line of the
        body's last statement. A compound last statement leaves its join open, and no statement owns that join, so the
        branch takes line 0. An empty body keeps the line around it, the `if` or loop line the caller already holds."""
        return self.function.located_artificial() if _ends_compound(body) else self._last_line(body)

    def _last_line(self, body: tuple[Stmt, ...]) -> AbstractContextManager[None]:
        """The line of the instructions that close `body` before its branch, which is its last statement's line. A
        compound last statement or an empty body has none, so they keep the line around them."""
        if not body or _ends_compound(body):
            return nullcontext()
        return self.function.located(body[-1].span)


def _ends_compound(body: tuple[Stmt, ...]) -> bool:
    return bool(body) and isinstance(body[-1], COMPOUND)


def _computed(body: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
    """The statements a ring's loop prints for its body. The copy markers are its issue, wait and barrier. A Sync at
    either end is adjacent to that barrier, which the loop's head already executes on every pass, including the last."""
    rest = [stmt for stmt in body if not isinstance(stmt, COPY_MARKERS)]
    if rest and isinstance(rest[0], Sync):
        rest = rest[1:]
    if rest and isinstance(rest[-1], Sync):
        rest = rest[:-1]
    return tuple(rest)
