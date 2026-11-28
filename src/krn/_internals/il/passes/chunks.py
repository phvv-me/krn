"""The chunks pass: a declared reduction or scan along an axis longer than a block's share runs as phases over chunks.

A kernel whose block takes a whole row of `n` elements and reduces or scans it leaves most of the device idle when it
has few rows. The plan then cuts the axis into `chunks` pieces of `chunk` elements, one block each, and the kernel
becomes a sequence of phases separated by a grid barrier (`Barrier(DEVICE)` at the top level of the body, which the
legal stage turns into separate launches sharing the workspace, or into a cooperative grid sync where the target has
one):

- a reduction's phase has each block reduce its own chunk and store the partial in the workspace;
- a later phase reads a reduction's value as the fold of the partials in chunk order, and a scan's value as the scan of
  the chunk joined with the combined partials of the chunks before it (after it, for a reverse scan);
- a value that a later phase needs is computed again there from the loads: nothing but the workspace and the kernel's
  parameters lives across a barrier, so each phase is a launch of its own.

The number of phases is the depth of the reductions: softmax is three (the maximum, the sum, the normalized values),
a cumulative sum two. Every phase is built from the declared operations alone, and the source never names a chunk.

The pass reads the kernel's top level, one rank-1 tile along the axis, in the portable stage before `tiles`. A kernel
it cannot cut, or has no reason to (too few elements, a grid that already fills the device, an order the contract
pins), is returned as it is with one decision that says why. The chunk count follows from the target's resident
blocks and the length, never from the user.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import cached_property
from math import prod
from typing import TypeIs

from krn._internals.dataclass import node, value
from krn.compiler.contract import ReductionOrder
from krn.compiler.dtypes import Dtype
from krn.compiler.ir import Fn
from krn.compiler.ir import Op as Arith

from ..builder import Builder
from ..context import Context, Pass, Refusal
from ..host import evaluate
from ..ops import (
    Arange,
    Atomic,
    Axis,
    Barrier,
    BarrierScope,
    Binary,
    Broadcast,
    Cast,
    CombineOp,
    Const,
    Fill,
    For,
    If,
    Index,
    IndexKind,
    Intrinsic,
    Load,
    MakeView,
    Math,
    Op,
    Raise,
    Select,
    Store,
    TileFold,
    TileLoad,
    TileRaise,
    TileReduce,
    TileScan,
    TileStore,
    Unary,
    ViewDim,
    While,
)
from ..regions import Decision, Kernel, Launch, Region, Workspace, max_id, walk
from ..size import row_bucket
from ..types import INDEX, Level, PtrType, Space, TileType, Type, element, with_dtype
from ..values import Ids, Value
from ..verify import divergent_values
from .collectives import Machine, SizeClass, accumulator, combine, identity, moments_join
from .pairs import OnlineKind, TileOnline

type Declared = TileReduce | TileScan | TileOnline | TileFold  # the declared operations a row is cut for
DECLARED = (TileReduce, TileScan, TileOnline, TileFold)
CLONEABLE = (
    Const, Index, MakeView, ViewDim, TileLoad, TileStore, Store, Fill, Arange, Broadcast, Unary, Binary, Math, Select,
    Cast, TileReduce, TileScan, TileOnline, TileFold, TileRaise,
)  # fmt: skip
EFFECTS = (TileStore, Store)  # the ops a row's chain ends in
# the ops with no effect but their result; a tile raise checks each element of its rows, in the phase that tests it
PURE = (*(kind for kind in CLONEABLE if kind not in (*EFFECTS, TileRaise)), Load)
PURE_NAMES = ("libm.", "fast.", "table.", "header.", "grid.", "block.")  # the intrinsics that only read or compute


def pure(op: Op) -> bool:
    """Whether `op` has no effect but its result: a pure kind, or an intrinsic that only computes or reads a fact."""
    return isinstance(op, PURE) or (isinstance(op, Intrinsic) and op.name.startswith(PURE_NAMES))


def _moments(op: Declared) -> bool:
    return isinstance(op, TileOnline) and op.kind is OnlineKind.MOMENTS


def guard(op: Op) -> TypeIs[If]:
    """Whether `op` is a check: an `if` with no else whose then part computes and ends in a failure."""
    return (
        isinstance(op, If)
        and not op.orelse.ops
        and bool(op.then.ops)
        and isinstance(op.then.ops[-1], Raise)
        and all(pure(inner) for inner in op.then.ops[:-1])
    )


def cloneable(op: Op) -> bool:
    """Whether a phase may rebuild `op` where it needs it: what a chunked row is made of, the pure intrinsics, and a
    check of the row (an empty mean), which runs in the phase that holds the value it tests."""
    return isinstance(op, CLONEABLE) or (isinstance(op, Intrinsic) and pure(op)) or guard(op)


def _anchor(op: TileStore | Store | If | TileRaise) -> Value:
    """The value that decides the phase of a store or a check.

    It is what the store writes, or what the check tests."""
    return op.cond if isinstance(op, If | TileRaise) else op.value


ORDERED = frozenset({CombineOp.ADD, CombineOp.MUL})  # the operators whose float result depends on the order of the fold


def combining(op: Declared) -> CombineOp:
    """The operator a declared operation folds with.

    It is the operation's own, the one statistic of a fold, or the sum that an online pair's total is."""
    match op:
        case TileOnline():
            return CombineOp.ADD
        case TileFold(kinds=(kind,)):
            return CombineOp(kind.value)
        case TileFold():
            raise Unchunked("a fold of several statistics has no chunked form yet")
    return op.op


def _operand(op: Declared) -> Value:
    """The tile a declared operation reads: a fold's one operand, any other's `x`."""
    return op.xs[0] if isinstance(op, TileFold) else op.x


def _tile_shape(value_: Value) -> tuple[int, ...]:
    """The shape of a tile value; a scalar is the shape of no axes."""
    return value_.type.shape if isinstance(value_.type, TileType) else ()


def _is_row_local(op: Op) -> bool:
    """Whether `op` reduces or scans each row of a tile apart.

    It runs along an axis past the first, which the cut leaves whole, so each chunk computes it for its own rows with no
    partials (cross entropy's log-sum-exp of each row)."""
    if not isinstance(op, TileReduce | TileScan | TileOnline):
        return False
    tile = op.x.type
    return isinstance(tile, TileType) and len(tile.shape) >= 2 and op.axis != 0


class Unchunked(Exception):
    """The kernel stays one block, for `reason`, which the pass records."""


@value
class Plan:
    """How one row of `shape` is cut: its first axis, `n` long, into `chunks` pieces of `chunk`, over `rows` blocks of
    `threads`."""

    n: int
    chunk: int
    chunks: int
    rows: int
    threads: int
    resident: int
    shape: tuple[int, ...]


def _ceil(number: int, divisor: int) -> int:
    return -(-number // divisor)


class _RowsLoop:
    """A kernel whose declared chain sits in a rows loop (an `items` loop or a loop over the rows), as the kernel it is
    with the loop's rows on the grid: the loop's index is the block's `x`, its body the top level. A row of a long axis
    is then one column of blocks (the chunks of its row take the grid's `y`), where a loop of rows leaves one row to one
    thread or one block, and chunking at the top level alone would never fire. A kernel with no such loop is its own
    flattening."""

    def __init__(self, kernel: Kernel) -> None:
        self.kernel = kernel

    def flatten(self) -> Kernel:
        kernel = self.kernel
        holders = [op for op in kernel.body.ops if isinstance(op, For | While | If) and self._holds_declared(op)]
        if not holders:
            return kernel
        if len(holders) != 1 or kernel.body.ops[-1] is not holders[0]:
            raise Unchunked("its declared reductions stand in one rows loop that must end the body")
        loop = self._loop(holders[0])
        index, stop, invariant = self._rows(loop)
        body = loop.body.ops[:-1] if loop.body.ops and loop.body.ops[-1].terminator else loop.body.ops
        b = Builder(Ids(max_id(kernel) + 1))
        with b.region() as made:
            count = b.const(stop, INDEX, name="rows") if isinstance(stop, int) else stop
            row = b.index(IndexKind.BLOCK_ID, Axis.X, index.type, name="row")
        indices = {index, loop.cond.args[0]} if isinstance(loop, While) else {index}  # the loop's index, both its names
        moved = [op.remap(lambda found: row if found in indices else found) for op in body]  # nested regions too
        keep = {count, *kernel.launch.block}  # the launch extents are read by the host, not by an operation
        ops = self._live((*kernel.body.ops[:-1], *invariant, *made.ops, *self._once(moved, b)), keep)
        return replace(kernel, body=Region(kernel.body.args, tuple(ops)), launch=Launch((count,), kernel.launch.block))

    @staticmethod
    def _once(ops: list[Op], b: Builder) -> list[Op]:
        """The row's atomics, each run by the first thread of its block.

        The row's body runs in every thread of the block where the loop ran it once, and a store of the row's one value
        is the same in every thread, but an atomic adds again in each. A row that reads what an atomic returns, or
        holds one inside a branch or a loop, stays in its loop."""
        inside = {id(op): [inner for region in op.regions() for inner in walk(region)] for op in ops}
        read = {operand for op in ops for inner in (op, *inside[id(op)]) for operand in inner.operands()}
        guarded: list[Op] = []
        for op in ops:
            if any(isinstance(inner, Atomic) for inner in inside[id(op)]):
                raise Unchunked("an atomic inside a branch or a loop of its row would run in every thread of a block")
            if not isinstance(op, Atomic):
                guarded.append(op)
                continue
            if any(result in read for result in op.results):
                raise Unchunked("it reads what an atomic of its row returns, which one thread of the block would get")
            with b.region() as made:
                first = b.binary(Arith.EQ, b.index(IndexKind.THREAD_RANK), b.const(0, INDEX))
                with b.if_(first) as lead, lead.then():
                    b.emit(op)
            guarded.extend(made.ops)
        return guarded

    @staticmethod
    def _loop(holder: For | While | If) -> For | While:
        """The loop that counts the rows. An `items` loop is planned in two layouts that an `if` chooses between (the
        threads' grid layout, and the flat one that walks the items by one index): the flat layout is the one a block
        per row takes, since each row is then an item of that index."""
        if isinstance(holder, If):
            flat = next((op for op in holder.orelse.ops if isinstance(op, While)), None)
            if flat is None:
                raise Unchunked("its items loop has no flat layout to take the rows from")
            return flat
        return holder

    @staticmethod
    def _holds_declared(holder: For | While | If) -> bool:
        return any(isinstance(op, DECLARED) for inner in holder.regions() for op in walk(inner))

    def _rows(self, loop: For | While) -> tuple[Value, Value | int, list[Op]]:
        """The row index the body reads, how many rows the loop runs, and the ops that compute that count outside the
        loop. A loop over `0..rows` in steps of one, or an `items` loop whose condition compares its index with the
        count. The count is an integer when it is a constant, else the value (a runtime extent such as `x.shape[0]`)
        defined before the loop, which becomes the grid's x extent as it is. An items loop's limit is a select between
        the grid layout's per-thread limit and the number of items, and it is the number of items that counts the rows.
        A count the condition computes from values defined before the loop (a cast of an extent, say) is loop
        invariant, wherever the bridge placed it: the ops that compute it move to the top level."""
        known = {r: op.value for op in self.kernel.body.ops if isinstance(op, Const) for r in op.results}
        outside = {*self.kernel.params, *(r for op in self.kernel.body.ops[:-1] for r in op.results)}
        selects = {r: op for op in self.kernel.body.ops[:-1] if isinstance(op, Select) for r in op.results}
        if isinstance(loop, For):
            known.update({r: op.value for op in loop.body.ops if isinstance(op, Const) for r in op.results})
            if loop.inits or known.get(loop.start) != 0 or known.get(loop.step) != 1:
                raise Unchunked("its rows loop carries values, or does not run from 0 in steps of 1")
            stop = loop.stop
        else:
            known.update({r: op.value for op in loop.cond.ops if isinstance(op, Const) for r in op.results})
            test = next((o for o in loop.cond.ops if isinstance(o, Binary) and o.op is Arith.LT), None)
            if len(loop.inits) != 1 or test is None or test.lhs != loop.cond.args[0]:
                raise Unchunked("its items loop is not the one counted loop over its rows")
            stop = selects[test.rhs].other if test.rhs in selects else test.rhs
        if isinstance(count := known.get(stop), int) and not isinstance(count, bool):
            return loop.body.args[0], count, []
        inside = loop.cond.ops if isinstance(loop, While) else ()
        return loop.body.args[0], stop, self._invariant(stop, inside, outside)

    @staticmethod
    def _invariant(stop: Value, inside: tuple[Op, ...], outside: set[Value]) -> list[Op]:
        """The ops of `inside` that compute `stop` from values defined `outside`, in dependence order: they are pure
        and read nothing the loop defines. None when `stop` is already outside."""
        defs = {r: op for op in inside for r in op.results}
        order: list[Op] = []
        pending = [stop]
        while pending:
            value_ = pending.pop()
            if value_ in outside:
                continue
            op = defs.get(value_)
            if op is None or not pure(op):
                raise Unchunked("its row count is computed inside the rows loop, so the grid cannot take it")
            if op in order:
                order.remove(op)  # a value both needed early and late: after everything it reads
            order.append(op)
            pending.extend(op.operands())
        return order[::-1]

    @staticmethod
    def _live(ops: tuple[Op, ...], keep: set[Value]) -> list[Op]:
        """The ops that matter, in order: every one with an effect (a store, an atomic, a barrier), the values in
        `keep` and what they read, inside their regions too. The loop's own step to the next row and an items loop's
        other layout are not."""
        live: set[Value] = set(keep)
        kept: list[Op] = []
        for op in reversed(ops):
            if not pure(op) or any(r in live for r in op.results):
                kept.append(op)
                live.update(op.operands())
                live.update(v for region in op.regions() for inner in walk(region) for v in inner.operands())
        return kept[::-1]


class ChunkPass(Pass):
    """Cuts the long declared reductions and scans of a portable kernel into phases over chunks.

    The rows of a kernel are the grid's blocks. When their count is a runtime value (`x.shape[0]`), the plan assumes the
    lower bound of its power-of-two bucket (`size.row_bucket`), read from the call's `scalars`, so a plan is keyed by
    the bucket of the row extent and never by its size, and the chunk count is at most 2x off; a count the host cannot
    read is a `Refusal`. Left without `scalars`, the rows are assumed few (one): the case that wants chunks. The
    grid's x extent and the workspace count are expressions of the runtime value either way."""

    def __init__(self, scalars: Mapping[str, int | float] | None = None) -> None:
        self.scalars = scalars

    def run(self, kernel: Kernel, context: Context) -> Kernel:
        """A rows loop whose rows are a size class each gets the level that class needs: a GRID class row is cut into
        chunks, a BLOCK class row is a block of the grid's x axis with no cut (its block reduce is then reached by every
        thread of the block, which a per-thread `items` loop would not allow), and a THREAD or GROUP class row stays
        in its loop, which `tiles` shares out over threads or groups."""
        span = None
        try:
            flat = _RowsLoop(kernel).flatten()
            reds = [op for op in flat.body.ops if isinstance(op, DECLARED)]
            if not reds:
                return kernel
            span = reds[0].span
            row, n, machine = self._shape(flat, context, reds)
            size = machine.size_class(n)
            if size is SizeClass.GRID:
                try:
                    built = _Phases(flat, self._cut(flat, row, n, machine), context).build()
                    self._checked(built)
                    how = "the rows of its loop are the blocks of the grid's x axis, and the chunks of a row its y axis"
                except Unchunked as declined:
                    if flat is kernel:
                        raise
                    # a row too long for one thread's own tile still runs as a block per row, uncut
                    built, how = flat, f"a {size} class row of {n} elements is one block per row, uncut: {declined}"
            elif size is SizeClass.BLOCK and flat is not kernel:
                built, how = flat, f"a {size} class row of {n} elements is one block of the grid's x axis, with no cut"
            else:
                raise Unchunked(
                    f"{machine.rows} rows of {n} elements are a {size} class row on {machine.arch}: the target's "
                    f"{machine.resident} resident blocks across the rows, and {machine.threads} threads (cut points "
                    "provisional)"
                )
        except Unchunked as unchunked:
            return replace(
                kernel, decisions=(*kernel.decisions, Decision("chunks", "kept one block", str(unchunked), span))
            )
        if flat is kernel:
            return built
        mapped = Decision("chunks", "rows loop on the grid", how, span)
        return replace(built, decisions=(*built.decisions, mapped))

    def _crossing_row(self, reds: Sequence[Declared]) -> tuple[int, ...]:
        """The one shape the reductions across rows run over; each row-local tile shares its first axis."""
        lengths = {self._row(red) for red in reds if not _is_row_local(red)}
        if len(lengths) != 1:
            raise Unchunked(f"its reductions across rows run over {len(lengths)} shapes ({sorted(lengths)}), not one")
        row = lengths.pop()
        if any(_tile_shape(_operand(red))[0] != row[0] for red in reds if _is_row_local(red)):
            raise Unchunked("a reduction along its rows reads a tile of another row count than the cut")
        return row

    def _shape(
        self, kernel: Kernel, context: Context, reds: Sequence[Declared]
    ) -> tuple[tuple[int, ...], int, Machine]:
        """The row the crossing reductions run over, the elements of the largest tile, and the machine.

        The row is a shape, cut along its first axis; a row-local reduction rides along with the chunk of its rows, and
        the largest tile it reads sizes the cut."""
        row = self._crossing_row(reds)
        order = kernel.contract.reduction_order if kernel.contract is not None else ReductionOrder.ROUTINE
        grid = kernel.launch.grid
        rows = self._constant(kernel, grid[0]) or self._representative(kernel)
        if any(self._constant(kernel, extent) != 1 for extent in grid[1:]):
            raise Unchunked("its grid has more than one axis of blocks")
        work = max([prod(row), *(prod(_tile_shape(_operand(red))) for red in reds if _is_row_local(red))])
        return row, work, Machine.of(context.target, context.threads, order, rows)

    def _representative(self, kernel: Kernel) -> int:
        """The row count the plan assumes for a runtime count: the lower bound of its power-of-two bucket."""
        if self.scalars is None:
            return 1
        try:
            count = int(evaluate(kernel, kernel.launch.grid[0], self.scalars))
        except ValueError as unevaluable:
            raise Refusal("chunks", f"the row count of the grid cannot be read on the host: {unevaluable}") from None
        return row_bucket(count)

    @staticmethod
    def _checked(built: Kernel) -> None:
        """A cut row keeps its checks (an `if` that fails), and a later phase tests what it read back from the
        workspace. The verifier proves such a value alike in every thread of a block when no operation of the reading
        phase writes that workspace; a check it cannot prove would strand the barriers after it in the threads that did
        not fail, so the planned verifier would refuse the kernel, and the row is not cut."""
        divergent = divergent_values(built.body, (), block=True, workspaces=[w.ptr for w in built.workspaces])
        for op in built.body.ops:
            if guard(op) and op.cond in divergent:
                line = op.span.line if op.span is not None else 0
                raise Unchunked(
                    f"its check at line {line} tests a value the verifier cannot prove the same in every thread of a "
                    "block"
                )

    def _cut(self, kernel: Kernel, row: tuple[int, ...], work: int, machine: Machine) -> Plan:
        """The plan that cuts a GRID class row into chunks along its first axis.

        A row of one axis is cut into whole multiples of the block's threads; a row of several axes (a fold over all of
        them) into runs of its first axis, as many as the `work` elements ask for and its first axis holds. A row that
        cannot be cut raises the reason."""
        wanted = machine.chunks(work)
        if wanted == 1:  # phases around one chunk would only add a launch and a trip through the workspace
            raise Unchunked(
                f"{machine.rows} rows fill the target's {machine.resident} resident blocks, so each row is one chunk"
            )
        self._chunkable(kernel)
        self._reorderable(kernel, machine.order)
        self._unaliased(kernel)
        threads, first = machine.threads, row[0]
        chunk = _ceil(_ceil(first, wanted), threads) * threads if len(row) == 1 else _ceil(first, min(wanted, first))
        return Plan(
            n=first,
            chunk=chunk,
            chunks=_ceil(first, chunk),
            rows=machine.rows,
            threads=threads,
            resident=machine.resident,
            shape=row,
        )

    @staticmethod
    def _chunkable(kernel: Kernel) -> None:
        """Every operation at the top level of the body has a chunked form."""
        for op in kernel.body.ops:
            if not cloneable(op):
                name = op.name if isinstance(op, Intrinsic) else op.head
                raise Unchunked(f"{name} at the top level of the body has no chunked form")

    @staticmethod
    def _reorderable(kernel: Kernel, order: ReductionOrder) -> None:
        """A contract that pins how a float add or product folds keeps its row whole, since chunks reorder the fold."""
        for red in (op for op in kernel.body.ops if isinstance(op, DECLARED) and not _is_row_local(op)):
            if (
                order is not ReductionOrder.ROUTINE
                and combining(red) in ORDERED
                and element(_operand(red).type).is_float
            ):
                raise Unchunked(
                    f"the {order} order of its contract fixes how a float {combining(red)} folds, and chunks reorder it"
                )

    @staticmethod
    def _unaliased(kernel: Kernel) -> None:
        """A phase loads again what an earlier phase may have stored, so a tensor both loaded and stored stays whole."""
        made = {r: op for op in kernel.body.ops if isinstance(op, MakeView) for r in op.results}
        loaded = {made[op.view].ptr for op in kernel.body.ops if isinstance(op, TileLoad) and op.view in made}
        stored = {made[op.view].ptr for op in kernel.body.ops if isinstance(op, TileStore) and op.view in made}
        stored |= {op.ptr for op in kernel.body.ops if isinstance(op, Store)}
        if shared := loaded & stored:
            names = ", ".join(sorted(str(p) for p in shared))
            raise Unchunked(f"it loads and stores {names}, which a later phase would read changed")

    @staticmethod
    def _row(red: Declared) -> tuple[int, ...]:
        """The shape `red` runs over: a rank-1 tile along axis 0, or a tile a fold reduces whole (to scalars)."""
        tile = _operand(red).type
        if isinstance(red, TileFold):
            whole = isinstance(tile, TileType) and red.axes == tuple(range(len(tile.shape)))
            if not whole or len(red.kinds) != 1:
                raise Unchunked(f"a fold over {red.axes} of {tile} has no chunked form; one over every axis has")
            return tile.shape
        if not isinstance(tile, TileType) or len(tile.shape) != 1 or red.axis != 0:
            raise Unchunked(f"{red.head} runs over {tile}, and only a rank-1 tile along axis 0 is cut")
        if isinstance(red, TileReduce) and red.acc is not None:
            raise Unchunked("a reduction that accumulates onto a value has no chunked form")
        return tile.shape

    @staticmethod
    def _constant(kernel: Kernel, value_: Value) -> int | None:
        found = next((op for op in kernel.body.ops if value_ in op.results), None)
        return int(found.value) if isinstance(found, Const) and isinstance(found.value, int | bool) else None


@node
class _Reduction:
    """One declared reduction, scan or online pair of the kernel and the workspaces its partials go to: one a result,
    and for a moments pair one more for the lanes each chunk counted, which Chan's join weighs it by."""

    op: Declared
    parts: tuple[Value, ...]
    dtype: Dtype
    level: int  # the phase that computes its partials: the depth of its operand


class _Phases:
    """Builds the chunked kernel: a prologue of the launch values, then each phase, a grid barrier between them."""

    def __init__(self, kernel: Kernel, plan: Plan, context: Context) -> None:
        self.kernel = kernel
        self.plan = plan
        self.context = context
        self.builder = Builder(Ids(max_id(kernel) + 1))
        self.defs: dict[Value, Op] = {r: op for op in kernel.body.ops for r in op.results}

    @cached_property
    def levels(self) -> dict[Value, int]:
        """The depth of each value: the reductions and scans on the longest path from a load to it."""
        level: dict[Value, int] = {}
        for op in self.kernel.body.ops:
            depth = max((level.get(o, 0) for o in op.operands()), default=0)
            for result in op.results:
                level[result] = depth + (isinstance(op, DECLARED) and not _is_row_local(op))
        return level

    @cached_property
    def stores(self) -> list[TileStore | Store | If | TileRaise]:
        """The row's effects, in order: its stores and its checks."""
        stores = [op for op in self.kernel.body.ops if isinstance(op, (*EFFECTS, TileRaise)) or guard(op)]
        if not any(isinstance(op, EFFECTS) for op in stores):
            raise Unchunked("it stores nothing from the reductions")
        return stores

    def build(self) -> Kernel:
        plan, b = self.plan, self.builder
        needed = self._needed()
        with b.region() as scope:
            rows = self._clone_value(self.kernel.launch.grid[0])
            block = tuple(self._clone_value(extent) for extent in self.kernel.launch.block)
            count = b.mul(rows, b.const(plan.chunks, rows.type), name="partials")  # a partial a row and a chunk
            grid = (rows, b.const(plan.chunks, INDEX, name="chunks"))
            last = max(self.levels.get(_anchor(s), 0) for s in self.stores)
            for phase in range(last + 1):
                _Phase(self, phase, needed).emit()
                if phase < last:
                    b.emit(Barrier(BarrierScope.DEVICE))
        why = (
            f"{' x '.join(map(str, plan.shape))} elements a row over {plan.rows} rows, a grid class row: {plan.chunks} "
            f"chunks of {plan.chunk} along its first axis "
            f"(the target's {plan.resident} resident blocks, cut points provisional), {last + 1} phases "
            f"({', '.join(self._names(needed))} partials in the workspace), grid barrier between them"
        )
        decisions = (*self.kernel.decisions, Decision("chunks", "cut the long axis", why, self.stores[0].span))
        return replace(
            self.kernel,
            body=scope.region,
            launch=Launch(grid, block),
            workspaces=(*self.kernel.workspaces, *(Workspace(ptr, count) for red in needed for ptr in red.parts)),
            decisions=decisions,
        )

    def _needed(self) -> list[_Reduction]:
        """The reductions and scans the stores depend on, in program order, each with a workspace for its partials."""
        reached: set[Value] = set()
        pending = [_anchor(s) for s in self.stores]
        while pending:
            current = pending.pop()
            if current not in reached and (op := self.defs.get(current)) is not None:
                reached.add(current)
                pending.extend(op.operands())
        found = [
            op
            for op in self.kernel.body.ops
            if isinstance(op, DECLARED) and not _is_row_local(op) and any(r in reached for r in op.results)
        ]
        result: list[_Reduction] = []
        number = 0
        for op in found:
            dtype = accumulator(element(_operand(op).type), combining(op))
            pointers = []
            for _ in range(len(op.results) + _moments(op)):
                pointers.append(self.builder.value(PtrType(Space.GLOBAL, dtype), f"partials{number}"))
                number += 1
            result.append(_Reduction(op, tuple(pointers), dtype, self.levels[_operand(op)]))
        return result

    def _names(self, needed: list[_Reduction]) -> list[str]:
        return [f"{red.op.head} {self._named(red.op)}" for red in needed]

    @staticmethod
    def _named(op: Declared) -> str:
        """What a declared operation folds, for a decision: its kind, its statistics or its operator."""
        match op:
            case TileOnline():
                return op.kind
            case TileFold():
                return ", ".join(op.kinds)
        return op.op

    def _clone_value(self, value_: Value) -> Value:
        return _Phase(self, -1, []).value(value_)


class _Phase:
    """One phase: every value it needs is rebuilt here from the loads, the parameters and the workspace."""

    def __init__(self, owner: _Phases, number: int, needed: list[_Reduction]) -> None:
        self.owner = owner
        self.number = number
        self.needed = needed
        self.b = owner.builder
        self.plan = owner.plan
        self.env: dict[Value, Value] = {}
        self.folds: dict[int, Value] = {}
        self._part: Value | None = None
        self._row: Value | None = None

    def emit(self) -> None:
        """The partials of the reductions whose operands this phase can compute, and the stores of this depth."""
        for red in self.needed:
            if red.level == self.number:
                with self.b.at(red.op.span):
                    self._publish(red)
        for store in self.owner.stores:
            if self.owner.levels.get(_anchor(store), 0) == self.number:
                with self.b.at(store.span):
                    self._rebuild(store)

    def _publish(self, red: _Reduction) -> None:
        """The chunk's partial, stored once by the first thread of the block into slot `row * chunks + part`."""
        b = self.b
        chunk = self.value(_operand(red.op))
        if combining(red.op) is not CombineOp.COUNT:  # a count reads no values, so there is nothing to convert
            chunk = self._convert(chunk, red.dtype)
        partials = self._partials(red, chunk)
        slot = b.add(b.mul(self.row, b.const(self.plan.chunks, INDEX)), self.part)
        first = b.binary(Arith.EQ, b.index(IndexKind.THREAD_RANK), b.const(0, INDEX))
        with b.if_(first) as lead, lead.then():
            for ptr, partial in zip(red.parts, partials, strict=True):
                b.store(ptr, slot, partial)

    def _partials(self, red: _Reduction, chunk: Value) -> tuple[Value, ...]:
        """The chunk's partials, one a workspace.

        They are an online pair (and a moments pair's lanes), a fold's statistic over every axis, or a reduction's
        total."""
        b = self.b
        match red.op:
            case TileOnline():
                pair = tuple(b.value(red.dtype, name) for name in ("first", "second"))
                b.emit(replace(red.op, x=chunk, results=pair))
                counted = (
                    (self._convert(b.tile_reduce(CombineOp.COUNT, chunk, 0), red.dtype),) if _moments(red.op) else ()
                )
                return (*pair, *counted)
            case TileFold():
                return b.tile_fold(red.op.kinds, (chunk,), red.op.axes)
        return (b.tile_reduce(combining(red.op), chunk, 0),)

    # values

    @property
    def part(self) -> Value:
        if self._part is None:
            self._part = self.b.index(IndexKind.BLOCK_ID, Axis.Y, name="part")
        return self._part

    @property
    def row(self) -> Value:
        if self._row is None:
            self._row = self.b.index(IndexKind.BLOCK_ID, Axis.X, name="row")
        return self._row

    def value(self, original: Value) -> Value:
        """`original` in this phase: itself for a parameter, a joined partial for a reduction of an earlier phase, and
        otherwise its defining operation rebuilt here, on demand, over the chunk."""
        if original not in self.env:
            op = self.owner.defs.get(original)
            if op is None:
                return original
            self._rebuild(op)
        return self.env[original]

    def _rebuild(self, op: Op) -> None:
        match op:
            case TileReduce() | TileScan() | TileOnline() | TileFold() if (red := self._reduction(op)) is not None:
                self._join(red)
            case TileLoad() | TileStore():
                self._windowed(op)
            case Arange():
                self._arange(op)
            case Store():
                self._once(op)
            case If() if guard(op):
                self._checked(op)
            case _:
                self._commit(op, op.map_operands(self.value))

    def _checked(self, op: If) -> None:
        """A check of the row: the test and what the failure reports are rebuilt before the branch (a value built inside
        it would not exist outside), then the branch fails as the source's does."""
        b = self.b
        defined = {r for inner in op.then.ops for r in inner.results}
        for inner in op.then.ops:
            for operand in inner.operands():
                if operand not in defined:
                    self.value(operand)
        cond = self.value(op.cond)
        with b.if_(cond) as branch, branch.then():
            for inner in op.then.ops:
                if isinstance(inner, Raise):
                    b.emit(inner.map_operands(self.value))
                else:
                    self._commit(inner, inner.map_operands(self.value))

    def _once(self, op: Store) -> None:
        """A scalar store of a value every chunk of the row holds alike (a row's total): one thread of the row's first
        chunk writes it, so the row is stored once, not once a chunk."""
        b = self.b
        mapped = op.map_operands(self.value)
        first = b.binary(Arith.EQ, b.index(IndexKind.THREAD_RANK), b.const(0, INDEX))
        chunk = b.binary(Arith.EQ, self.part, b.const(0, INDEX))
        with b.if_(b.binary(Arith.LAND, first, chunk)) as only, only.then():
            b.emit(mapped)

    def _reduction(self, op: Declared) -> _Reduction | None:
        return next((red for red in self.needed if red.op is op), None)

    def _commit(self, op: Op, rebuilt: Op) -> None:
        """Emits `rebuilt`, `op` over this phase's values, with fresh results whose tile types are cut to the chunk."""
        results = tuple(self.b.value(self._cut(r.type), r.name) for r in op.results)
        self.b.emit(replace(rebuilt, results=results))
        self.env.update(zip(op.results, results, strict=True))

    def _cut(self, type_: Type) -> Type:
        """A tile of the cut's rank whose first axis is the cut one, with that axis cut to the chunk."""
        shape = self.plan.shape
        if isinstance(type_, TileType) and len(type_.shape) == len(shape) and type_.shape[0] == shape[0]:
            return TileType(type_.dtype, (self.plan.chunk, *type_.shape[1:]), type_.layout)
        return type_

    def _arange(self, op: Arange) -> None:
        """The counting tile of the chunk.

        Along the cut axis it starts `part * chunk` further on; along another axis (cross entropy's class index) it is
        the same in every chunk."""
        if op.axis != 0 or self._cut(op.results[0].type) == op.results[0].type:
            self._commit(op, op.map_operands(self.value))
            return
        b = self.b
        start = None if op.start is None else self.value(op.start)
        type_ = element(op.results[0].type) if start is None else start.type
        offset = b.mul(b.cast(self.part, type_), b.const(self.plan.chunk, type_))
        self._commit(op, replace(op, start=offset if start is None else b.add(start, offset)))

    def _windowed(self, op: TileLoad | TileStore) -> None:
        """A load or store of the chunk: the start of the cut axis moves by `part * chunk`, its extent is the chunk, and
        the stop stays where the row ended, so the last chunk reads and writes only what exists."""
        b, plan = self.b, self.plan
        starts = [self.value(s) for s in op.starts]
        bounds = [None if bound is None else self.value(bound) for bound in op.bounds]
        axis = op.squeezed.index(False)
        first = starts[axis]
        if bounds[axis] is None:
            bounds[axis] = b.add(first, b.const(plan.n, first.type))
        starts[axis] = b.add(first, b.mul(b.cast(self.part, first.type), b.const(plan.chunk, first.type)))
        cut = {
            "view": self.value(op.view),
            "starts": tuple(starts),
            "extents": tuple(plan.chunk if a == axis else e for a, e in enumerate(op.extents)),
            "bounds": tuple(bounds),
        }
        match op:
            case TileStore():
                rebuilt = replace(op, value=self.value(op.value), **cut)
            case TileLoad():
                rebuilt = replace(op, **cut)
        self._commit(op, rebuilt)

    # joined partials

    def _join(self, red: _Reduction) -> None:
        """The value of a reduction or scan of an earlier phase: the fold of every partial, or the scan of the chunk
        joined with the partials of the chunks before it."""
        b, op = self.b, red.op
        original = op.results[0]
        result = element(original.type)
        if isinstance(op, TileOnline):
            self._join_online(red, op)
            return
        if isinstance(op, TileReduce | TileFold):
            self._give(original, self._fold(red.parts[0], combining(op)))
            return
        chunk = self._convert(
            self.value(op.x), red.dtype
        )  # the scan accumulates in `red.dtype`, rounded once at the end
        scanned = b.value(chunk.type, original.name)
        b.emit(replace(op, x=chunk, results=(scanned,)))
        carry = b.fill(self._carry(red), (self.plan.chunk,))
        self.env[original] = self._convert(combine(b, op.op, carry, scanned), result)

    def _give(self, original: Value, total: Value) -> None:
        """A reduction's scalar total as the value `original` stood for: in its dtype, as a tile when it kept dims."""
        total = self._convert(total, element(original.type))
        shape = original.type
        self.env[original] = total if not isinstance(shape, TileType) else self.b.fill(total, shape.shape)

    def _partial(self, parts: Value, chunk: Value) -> Value:
        """The partial that chunk `chunk` of this row stored in `parts`."""
        base = self.b.mul(self.row, self.b.const(self.plan.chunks, INDEX))
        return self.b.load(parts, self.b.add(base, chunk))

    def _join_online(self, red: _Reduction, op: TileOnline) -> None:
        """The pair of an online reduction over all chunks: the partials joined in chunk order by the pair's combine."""
        b, plan = self.b, self.plan
        zero, stop = b.const(0, INDEX), b.const(plan.chunks, INDEX)
        if op.kind is OnlineKind.SOFTMAX:
            first, second = red.parts
            top = self._fold(first, CombineOp.MAX)
            head = self._rescaled(first, second, zero, top)
            with b.for_(Level.SERIAL, b.const(1, INDEX), stop, inits=(head,), name="chunk") as loop:
                loop.yield_(b.add(loop.carried[0], self._rescaled(first, second, loop.index, top)))
            self._give(op.results[0], top)
            self._give(op.results[1], loop.results[0])
            return
        mean, spread, counted = red.parts
        state = (counted, mean, spread)  # the order of Chan's join: count, mean, m2
        with b.for_(
            Level.SERIAL, b.const(1, INDEX), stop, inits=tuple(self._partial(p, zero) for p in state), name="chunk"
        ) as loop:
            loop.yield_(*moments_join(b, tuple(loop.carried), tuple(self._partial(p, loop.index) for p in state)))
        self._give(op.results[0], loop.results[1])
        self._give(op.results[1], loop.results[2])

    def _rescaled(self, peaks: Value, totals: Value, chunk: Value, top: Value) -> Value:
        """The total of chunk `chunk` carried from its own peak to the row's `top`."""
        b = self.b
        return b.mul(self._partial(totals, chunk), b.math(Fn.EXP, b.sub(self._partial(peaks, chunk), top)))

    def _convert(self, x: Value, dtype: Dtype) -> Value:
        """`x` as `dtype`: itself when it already is, else its conversion."""
        return x if element(x.type) == dtype else self.b.cast(x, with_dtype(x.type, dtype))

    def _fold(self, parts: Value, op: CombineOp) -> Value:
        """The partials of every chunk of the row in chunk order, combined by `op`."""
        b = self.b
        first = self._partial(parts, b.const(0, INDEX))
        with b.for_(
            Level.SERIAL, b.const(1, INDEX), b.const(self.plan.chunks, INDEX), inits=(first,), name="chunk"
        ) as loop:
            loop.yield_(combine(b, op, loop.carried[0], self._partial(parts, loop.index)))
        return loop.results[0]

    def _carry(self, red: _Reduction) -> Value:
        """The combined partials of the chunks a scan starts after: those before this chunk, or after it when it runs
        in reverse, and the operator's identity when there are none."""
        b, plan = self.b, self.plan
        base = b.mul(self.row, b.const(plan.chunks, INDEX))
        neutral = identity(b, combining(red.op), red.dtype)
        reverse = isinstance(red.op, TileScan) and red.op.reverse
        count = b.sub(b.const(plan.chunks - 1, INDEX), self.part) if reverse else self.part
        edge = plan.chunks - 1 if reverse else 0
        parts = red.parts[0]
        first = b.load(parts, b.add(base, b.const(edge, INDEX)))
        step = -1 if reverse else 1
        with b.for_(Level.SERIAL, b.const(1, INDEX), count, inits=(first,), name="chunk") as loop:
            slot = b.add(base, b.add(b.const(edge, INDEX), b.mul(loop.index, b.const(step, INDEX))))
            loop.yield_(combine(b, combining(red.op), loop.carried[0], b.load(parts, slot)))
        return b.select(b.binary(Arith.GT, count, b.const(0, INDEX)), loop.results[0], neutral)
