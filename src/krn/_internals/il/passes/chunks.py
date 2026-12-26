from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import replace
from functools import cached_property
from math import prod
from typing import TypeIs

from ....compiler.contract import ReductionOrder
from ....compiler.dtypes import Dtype
from ....compiler.ir import LANEWISE
from ....compiler.ir import Op as Arith
from ....facts.targets import Target
from ....frontend.geometry import Blocks
from ....runtime.settings import current_settings
from ...constants import ITEM_LAYOUTS, ROWS_ON_GRID
from ...dataclass import node, value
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
    Condition,
    Const,
    Declared,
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
    TileLoad,
    TileRaise,
    TileReduce,
    TileScan,
    TileStore,
    Unary,
    ViewDim,
    While,
    Yield,
    is_declared,
    tile_place,
)
from ..regions import Decision, Kernel, Launch, Region, Workspace, max_id, walk
from ..row_walk import RowWalk, chunk_count, fold_threads
from ..size import SERIAL_ELEMENTS, crowding, row_bucket, size_class
from ..types import INDEX, Level, PtrType, Space, TileType, Type, element, with_dtype
from ..values import Ids, Value
from ..verify import divergent_values
from .collectives import Machine, SizeClass, accumulator, combine, identity
from .exceptions import Kept
from .row_order import RowOrder, tensor_of
from .row_reads import RowReads, loaded_bytes
from .trips import Trips

CLONEABLE = (
    Const,
    Index,
    MakeView,
    ViewDim,
    Load,
    TileLoad,
    TileStore,
    Store,
    Fill,
    Arange,
    Broadcast,
    Unary,
    Binary,
    Math,
    Select,
    Cast,
    TileReduce,
    TileScan,
    TileRaise,
)
EFFECTS = (TileStore, Store)
COMPUTED = (Binary, Math, Select, TileReduce, TileScan, Unary)
PURE = tuple(kind for kind in CLONEABLE if kind not in (*EFFECTS, TileRaise))
PURE_NAMES = (*LANEWISE, "ldexp", "grid.", "block.")
GRID_PLACES = (IndexKind.BLOCK_ID, IndexKind.GRID_DIM, IndexKind.BLOCK_RANK)
GRID_NAMES = ("grid.",)

type _Shape = tuple[tuple[int, ...], int, Machine]


def pure(op: Op) -> bool:
    """Whether `op` has no effect but its result: a pure kind, or an intrinsic that only computes or reads a fact."""
    return isinstance(op, PURE) or (isinstance(op, Intrinsic) and op.name.startswith(PURE_NAMES))


def guard(op: Op) -> TypeIs[If]:
    """Whether `op` is a check: an `if` with no else whose then part computes and ends in a failure."""
    return (
        isinstance(op, If)
        and not op.orelse.ops
        and bool(op.then.ops)
        and isinstance(op.then.ops[-1], Raise)
        and all(pure(inner) for inner in op.then.ops[:-1])
    )


def _cloneable(op: Op) -> bool:
    """Whether a phase may rebuild `op` where it needs it.

    It may rebuild what a chunked row is made of, the pure intrinsics, and a check of the row (an empty mean), which
    runs in the phase that holds the value it tests."""
    return isinstance(op, CLONEABLE) or (isinstance(op, Intrinsic) and pure(op)) or guard(op)


def _may_always_run(op: Op) -> bool:
    """Whether `op` may run on the way of a branch that is not taken.

    It then reads no memory and changes none, and divides no integers, which the branch may keep from a zero."""
    if isinstance(op, Binary) and op.op in (Arith.DIV, Arith.MOD) and element(op.results[0].type).is_int:
        return False
    return isinstance(op, TileRaise | Yield) or guard(op) or (pure(op) and not isinstance(op, Load | TileLoad))


def _anchor(op: TileStore | Store | If | TileRaise) -> Value:
    """The value that decides the phase of a store or a check."""
    return op.cond if isinstance(op, If | TileRaise) else op.value


ORDERED = frozenset({CombineOp.ADD, CombineOp.MUL})
FIRST_PART = (("parts", "first"),)
STREAMED = 9
THREAD_VALUES = 16
FOLDED_BYTES = 256
SCANNED_ELEMENTS = 256


def _operand(op: Declared | TileStore) -> Value:
    """The tile that a declared operation reads, or the one that a store writes."""
    return op.value if isinstance(op, TileStore) else op.x


def _tile_shape(value_: Value) -> tuple[int, ...]:
    """The shape of a tile value; a scalar is the shape of no axes."""
    return value_.type.shape if isinstance(value_.type, TileType) else ()


def _axes(op: Declared) -> tuple[int, ...]:
    """The axes that `op` folds, or the one it scans."""
    return op.axes if isinstance(op, TileReduce) else (op.axis,)


def _is_row_local(op: Op) -> bool:
    """Whether `op` reduces or scans each row of a tile apart."""
    return is_declared(op) and len(_tile_shape(op.x)) >= 2 and 0 not in _axes(op)


def _fold_levels(body: Region) -> dict[Value, int]:
    """The depth of each value: the reductions and scans on the longest path from a load to it."""
    level: dict[Value, int] = {}
    for op in body.ops:
        depth = max((level.get(o, 0) for o in op.operands()), default=0)
        for result in op.results:
            level[result] = depth + (is_declared(op) and not _is_row_local(op))
    return level


@value
class Plan:
    """How one row of `shape` is cut: its first axis, `n` long, into `chunks` pieces of `chunk`, over `rows` blocks of
    `threads`."""

    n: int
    chunk: int
    chunks: int
    rows: int
    threads: int
    held: int
    shape: tuple[int, ...]


def _ceil(number: int, divisor: int) -> int:
    return -(-number // divisor)


@node
class _RowsLoop:
    """A kernel whose declared chain sits in a rows loop (an `items` loop or a loop over the rows), as the kernel it is
    with the loop's rows on the grid: the loop's index is the block's `x`, its body the top level."""

    kernel: Kernel

    def flatten(self) -> Kernel:
        kernel = self.kernel
        holders = [op for op in kernel.body.ops if isinstance(op, For | While | If) and self._holds_row(op)]
        if not holders:
            return kernel
        if len(holders) != 1 or kernel.body.ops[-1] is not holders[0]:
            raise Kept("its declared reductions stand in one rows loop that must end the body")
        if isinstance(loop := holders[0], If):
            return _RowsLoop(self._laid_flat(loop)).flatten()
        index, stop, invariant = self._rows(loop)
        b = Builder(Ids(max_id(kernel) + 1))
        with b.region() as made:
            count = b.const(stop, INDEX, name="rows") if isinstance(stop, int) else stop
            row = b.index(IndexKind.BLOCK_ID, Axis.X, index.type, name="row")
        indices = {index, loop.cond.args[0]} if isinstance(loop, While) else {index}
        body = (op for op in loop.body.ops if not op.terminator)
        moved = [op.remap(lambda found: row if found in indices else found) for op in body]
        keep = {count, *kernel.launch.block}
        ops = self._live((*kernel.body.ops[:-1], *invariant, *made.ops, *self._once(self._straight(moved, b), b)), keep)
        if any(self._places_block(op) for op in walk(Region((), tuple(ops))) if op not in made.ops):
            raise Kept("it reads its block's place in the grid, which moving its loop onto the grid would change")
        return replace(
            kernel,
            body=Region(kernel.body.args, tuple(RowOrder(ops).ordered())),
            launch=Launch((count,), kernel.launch.block),
        )

    @staticmethod
    def _once(ops: list[Op], b: Builder) -> list[Op]:
        """The row's atomics, each run by the first thread of its block."""
        inside = {id(op): [inner for region in op.regions() for inner in walk(region)] for op in ops}
        read = {operand for op in ops for inner in (op, *inside[id(op)]) for operand in inner.operands()}
        guarded: list[Op] = []
        for op in ops:
            if any(isinstance(inner, Atomic) for inner in inside[id(op)]):
                raise Kept("an atomic inside a branch or a loop of its row would run in every thread of a block")
            if not isinstance(op, Atomic):
                guarded.append(op)
                continue
            if any(result in read for result in op.results):
                raise Kept("it reads what an atomic of its row returns, which one thread of the block would get")
            with b.region() as made:
                first = b.binary(Arith.EQ, b.index(IndexKind.THREAD_RANK), b.const(0, INDEX))
                with b.if_(first) as lead, lead.then():
                    b.emit(op)
            guarded.extend(made.ops)
        return guarded

    def _laid_flat(self, holder: If) -> Kernel:
        """The kernel with the flat layout of its `items` loop alone, in which one loop counts the rows."""
        ops = holder.orelse.ops
        end = next((place for place, op in enumerate(ops, 1) if isinstance(op, While)), None)
        if ITEM_LAYOUTS not in holder.attrs or end is None:
            raise Kept("its rows loop stands in a branch")
        body = self.kernel.body
        return replace(self.kernel, body=Region(body.args, (*body.ops[:-1], *ops[:end])))

    @staticmethod
    def _holds_row(holder: For | While | If) -> bool:
        """Whether the loop's body works on whole rows: it reduces one, or an `items` loop stores one."""
        ops = [op for inner in holder.regions() for op in walk(inner)]
        stores = not isinstance(holder, For) and any(isinstance(op, TileStore) for op in ops)
        return stores or any(map(is_declared, ops))

    def _rows(self, loop: For | While) -> tuple[Value, Value | int, list[Op]]:
        """The row index the body reads, how many rows the loop runs, and the ops that compute that count outside the
        loop. A loop over `0..rows` in steps of one, or an `items` loop whose condition compares its index with the
        count."""
        known = {r: op.value for op in self.kernel.body.ops if isinstance(op, Const) for r in op.results}
        outside = {*self.kernel.params, *(r for op in self.kernel.body.ops[:-1] for r in op.results)}
        selects = {r: op for op in self.kernel.body.ops[:-1] if isinstance(op, Select) for r in op.results}
        if isinstance(loop, For):
            known.update({r: op.value for op in loop.body.ops if isinstance(op, Const) for r in op.results})
            counts = known.get(loop.start) == 0 and known.get(loop.step) == 1
            if loop.inits or not counts or Trips(self.kernel).changes(loop):
                raise Kept("its rows loop carries values or updates, or does not run from 0 in steps of 1")
            stop = loop.stop
        else:
            known.update({r: op.value for op in loop.cond.ops if isinstance(op, Const) for r in op.results})
            test = next((o for o in loop.cond.ops if isinstance(o, Binary) and o.op is Arith.LT), None)
            if len(loop.inits) != 1 or test is None or test.lhs != loop.cond.args[0]:
                raise Kept("its items loop is not the one counted loop over its rows")
            stop = selects[test.rhs].other if test.rhs in selects else test.rhs
        if isinstance(count := known.get(stop), int) and not isinstance(count, bool):
            return loop.body.args[0], count, []
        inside = loop.cond.ops if isinstance(loop, While) else ()
        return loop.body.args[0], stop, self._invariant(stop, inside, outside)

    @staticmethod
    def _invariant(stop: Value, inside: tuple[Op, ...], outside: set[Value]) -> list[Op]:
        """The ops of `inside` that compute `stop` from values defined `outside`, in dependence order.

        They are pure and read nothing the loop defines. There are none when `stop` is already outside."""
        defs = {r: op for op in inside for r in op.results}
        order: list[Op] = []
        pending = [stop]
        while pending:
            value_ = pending.pop()
            if value_ in outside:
                continue
            op = defs.get(value_)
            if op is None or not pure(op):
                raise Kept("its row count is computed inside the rows loop, so the grid cannot take it")
            if op in order:
                order.remove(op)
            order.append(op)
            pending.extend(op.operands())
        return order[::-1]

    @staticmethod
    def _straight(ops: Sequence[Op], b: Builder) -> list[Op]:
        """The row's operations, where a branch that reads no memory is a choice between what both its ways compute.

        Its folds may then be cut into chunks with the row's others. A check in it asks for its way too."""
        found: list[Op] = []
        for op in ops:
            inside = [inner for region in op.regions() for inner in region.ops]
            if not isinstance(op, If) or guard(op) or not all(map(_may_always_run, inside)):
                found.append(op)
                continue
            with b.region() as made:
                other = b.binary(Arith.EQ, op.cond, b.const(False, op.cond.type))
                for region, runs in ((op.then, op.cond), (op.orelse, other)):
                    for each in region.ops:
                        if isinstance(each, If | TileRaise):
                            way = b.fill(runs, _tile_shape(each.cond)) if isinstance(each, TileRaise) else runs
                            b.emit(replace(each, cond=b.binary(Arith.LAND, way, each.cond)))
                        elif not each.terminator:
                            b.emit(each)
                ends = (region.ops[-1].operands() for region in op.regions())
                for result, then, orelse in zip(op.results, *ends, strict=True):
                    b.emit(Select(op.cond, then, orelse, results=(result,)))
            found += made.ops
        return found

    @staticmethod
    def _places_block(op: Op) -> bool:
        """Whether `op` reads where its block stands in the grid.

        That is the block's index, the grid's size or a grid call. An `items` loop's own layout reads them too, for its
        first row and its step, which the rows loop on the grid drops."""
        if isinstance(op, Index):
            return op.kind in GRID_PLACES
        return isinstance(op, Intrinsic) and op.name.startswith(GRID_NAMES)

    @staticmethod
    def _live(ops: tuple[Op, ...], keep: set[Value]) -> list[Op]:
        """The ops that matter, in order: each with an effect, and what those and the values in `keep` read.

        An effect is a store, an atomic or a barrier, inside a region too. The loop's own step to the next row and an
        items loop's other layout do not matter."""
        live: set[Value] = set(keep)
        kept: list[Op] = []
        for op in reversed(ops):
            if not pure(op) or any(r in live for r in op.results):
                kept.append(op)
                live.update(op.operands())
                live.update(v for region in op.regions() for inner in walk(region) for v in inner.operands())
        return kept[::-1]


@node
class ChunkPass(Pass):
    """Gives each row of a portable kernel's loop the threads its length asks for, and cuts the long reductions and
    scans into phases over chunks."""

    scalars: Mapping[str, int | float] | None = None

    def run(self, kernel: Kernel, context: Context) -> Kernel:
        """A rows loop gets the level its rows' size class needs.

        A BLOCK class row is a block of the grid's x axis, of the threads its length asks for (`RowWalk.threads`), or
        several blocks where chunks of it finish sooner (`RowWalk.shortened`). Its block reduce is then
        reached by every thread of the block, which a per-thread `items` loop would not allow. A row that only scans
        is scanned in chunks in turn where it is long enough. A GROUP class row is a block of one group where that
        beats a thread a row (`is_apart`). Any other row stays in its loop, which `tiles` shares out over threads."""
        try:
            return self._mapped(kernel, context)
        except Kept as kept:
            span = next((op.span for op in walk(kernel.body) if is_declared(op)), None)
            decision = Decision("chunks", "kept one block", str(kept), span)
            return replace(kernel, decisions=(*kernel.decisions, decision))

    def _mapped(self, kernel: Kernel, context: Context) -> Kernel:
        """`kernel` with each row on the level that its size class needs, or as it is where it folds no row."""
        flat = _RowsLoop(kernel).flatten()
        reds = [op for op in flat.body.ops if is_declared(op)] or self._stored_rows(kernel, flat)
        if not reds:
            return kernel
        try:
            shape = self._shape(flat, context, reds)
        except Kept as uncut:
            if flat is kernel:
                raise
            return self._whole(flat, reds, context, uncut)
        if flat is kernel:
            return self._chunked(flat, reds, shape, context)
        if pieces := self._pieces(flat, reds, shape):
            return self._pieced(flat, reds, shape, context, pieces)
        return self._on_grid(flat, reds, shape, context)

    def _on_grid(self, flat: Kernel, reds: Sequence[Declared | TileStore], shape: _Shape, context: Context) -> Kernel:
        """`flat` with its rows on the blocks of the grid, each with the threads or the chunks it needs."""
        _, n, machine = shape
        if machine.size_class(n) is SizeClass.BLOCK:
            threads, _ = self._walk(flat).cut(context.target, machine.rows, n)
            flat = self._blocked(flat, context, threads, "the threads a row of this length asks for")
            context = context.launching(flat)
            shape = self._shape(flat, context, reds)
        built, how = self._leveled(flat, reds, shape, context)
        return replace(built, decisions=(*built.decisions, Decision("chunks", ROWS_ON_GRID, how, reds[0].span)))

    @staticmethod
    def _is_lone(op: TileReduce, made: Mapping[Value, Op], target: Target) -> bool:
        """Whether each line that `op` folds is short enough for a thread alone (`Target.lone_bytes`)."""
        shape = _tile_shape(op.x)
        longest = target.lone_values(max(1, loaded_bytes(op.x, made.get)))
        return len(shape) - 1 not in op.axes or prod(shape[axis] for axis in op.axes) <= longest

    def _whole(self, flat: Kernel, reds: Sequence[Declared | TileStore], context: Context, uncut: Kept) -> Kernel:
        """`flat` with a block a row, where a row holds tiles of several shapes, which no cut fits (`uncut`).

        A query that scores 1,000 keys of 64 values and sums as many holds tiles of 64, 1,000 and 64,000, and its folds
        decide the threads (`fold_threads`). Where every fold makes one value, the largest tile does. A row whose
        largest tile is no block's work stays with a thread, as `uncut` leaves it."""
        sizes = [
            (op, prod(made.type.shape))
            for op in flat.body.ops
            for made in op.results
            if isinstance(made.type, TileType)
        ]
        largest, rows = max(size for _, size in sizes), self._row_count(flat, context.target)
        if size_class(largest, context.threads, context.target) is not SizeClass.BLOCK:
            raise uncut
        folds = [(size, op) for op, size in sizes if isinstance(op, TileReduce) and size > 1]
        if folds:
            made = {result: op for op in flat.body.ops for result in op.results}
            lone = all(self._is_lone(op, made, context.target) for _, op in folds)
            threads = fold_threads(context.target, rows, largest, min(size for size, _ in folds), lone=lone)
        else:
            threads = RowWalk(again=True).threads(context.target, rows, largest)
        flat = self._blocked(flat, context, threads, "the threads a row of this work asks for")
        why = f"a row whose largest tile has {largest} elements is one block of the grid's x axis, uncut: {uncut}"
        built = self._reaching(flat, reds)
        return replace(built, decisions=(*built.decisions, Decision("chunks", ROWS_ON_GRID, why, reds[0].span)))

    def _leveled(
        self, flat: Kernel, reds: Sequence[Declared | TileStore], shape: _Shape, context: Context
    ) -> tuple[Kernel, str]:
        """`flat`, whose rows are the blocks of the grid, with the threads or the chunks a row needs, and why."""
        _, n, machine = shape
        size = machine.size_class(n)
        whole = f"a {size} class row of {n} elements is one block of {machine.threads} threads"
        full = machine.group_width > 1 and machine.rows >= machine.target.held(machine.threads)
        if full and self._staged(reds, machine.target.shared_bytes) > 1:
            with suppress(Kept):
                return self._in_turn(flat, reds, shape, context), f"{whole} of the grid's x axis"
        if self._takes_chunks(flat, reds, shape):
            try:
                built = self._chunked(flat, reds, shape, context)
            except Kept as declined:
                threads = machine.target.block_lanes(self._walk(flat).threads(machine.target, machine.rows, n))
                uncut = self._blocked(flat, context, threads, "the threads a row that no cut fits asks for")
                why = f"a {size} class row of {n} elements is one block of {threads} threads, uncut: {declined}"
                return self._reaching(uncut, reds), why
            return built, "the rows of its loop are the blocks of the grid's x axis, and the chunks of a row its y axis"
        if size is SizeClass.GROUP and self.is_apart(flat, reds, shape, context):
            grouped = self._blocked(flat, context, machine.group_width, "one group a row")
            return self._reaching(grouped, reds), f"a {size} class row of {n} elements is one block of a group of lanes"
        if size is SizeClass.BLOCK:
            try:
                return self._in_turn(flat, reds, shape, context), f"{whole} of the grid's x axis"
            except Kept:
                return self._reaching(flat, reds), f"{whole} of the grid's x axis, with no cut"
        raise self._unmapped(shape)

    @classmethod
    def _takes_chunks(cls, flat: Kernel, reds: Sequence[Declared | TileStore], shape: _Shape) -> bool:
        """Whether a row is cut: its chunks pay for their launches, or a scan along it would not fit the block's shared
        memory whole."""
        _, n, machine = shape
        if cls._staged(reds, machine.target.shared_bytes) > 1:
            return True
        chunks = chunk_count(n, machine.threads, machine.rows, machine.target)
        return cls._walk(flat).shortened(machine.target, machine.rows, chunks)

    @staticmethod
    def _walk(flat: Kernel) -> RowWalk:
        """What a block does to walk its row whole.

        The row is loaded once for each fold that waits for the one before, and once more to store it."""
        added = max(_fold_levels(flat.body).values(), default=0)
        loads = [op.results[0] for op in flat.body.ops if isinstance(op, TileLoad)]
        stores = [op.value for op in flat.body.ops if isinstance(op, TileStore)]
        loaded, stored = (sum(prod(_tile_shape(v)) * element(v.type).bits // 8 for v in vs) for vs in (loads, stores))
        read, written = (sum(prod(_tile_shape(v)) for v in vs) for vs in (loads, stores))
        worked = (op.x if is_declared(op) else op.results[0] for op in flat.body.ops if isinstance(op, COMPUTED))
        computed = sum(prod(tile.type.shape) for tile in worked if isinstance(tile.type, TileType))
        reads = added + bool(stored)
        scans = any(isinstance(op, TileScan) for op in flat.body.ops)
        return RowWalk(
            moved=loaded * reads + stored,
            once=loaded + stored,
            accesses=read * reads + written,
            computed=computed,
            added=added,
            again=reads > 1,
            scans=scans,
        )

    @staticmethod
    def _unmapped(shape: _Shape) -> Kept:
        _, n, machine = shape
        return Kept(
            f"{machine.rows} rows of {n} elements are a {machine.size_class(n)} class row on {machine.target.arch}, "
            f"which runs {machine.target.held(machine.threads)} blocks of {machine.threads} threads at once"
        )

    def _chunked(self, flat: Kernel, reds: Sequence[Declared | TileStore], shape: _Shape, context: Context) -> Kernel:
        """`flat` with its rows cut into chunks, one block a chunk."""
        row, n, machine = shape
        if not self._takes_chunks(flat, reds, shape):
            raise self._unmapped(shape)
        least = self._staged(reds, context.target.shared_bytes)
        built = _Phases(flat, self._cut(flat, row, n, machine, least), context).build()
        self._checked(built)
        return built

    def _in_turn(self, flat: Kernel, reds: Sequence[Declared | TileStore], shape: _Shape, context: Context) -> Kernel:
        """`flat` with one block a row, which scans a long row in chunks one after another.

        The threads of the block meet for each chunk, which the fewest do soonest: 30 running sums of 100,000 values
        took an R9700 95 us with 512 threads and 44 with 128, and a Thor 99 and 55 (2026-12-25). Long rows that fill a
        GPU go so too, since a cut row's stage leaves shared memory for two blocks a unit: 4,096 rows of 32,768 took an
        Arc B70 13.7 ms cut and 2.9 in turn (2026-12-26)."""
        threads = context.target.scan_threads
        narrow = self._blocked(flat, context, threads, "the threads a row that is scanned in turn asks for")
        lanes = context.launching(narrow)
        plan = self._streamed(narrow, shape[0], reds, self._shape(narrow, lanes, reds)[2])
        return _Serial(narrow, plan, lanes).build()

    @staticmethod
    def _stored_rows(kernel: Kernel, flat: Kernel) -> list[TileStore]:
        """The stores of rows on the grid that reduce nothing. A thread a row stays better where a loop or a product is
        left in the row, which every thread of its block would run."""
        if flat is kernel:
            return []
        for op in walk(flat.body):
            if not (_cloneable(op) or op.terminator or isinstance(op, Barrier | If | Atomic)):
                raise Kept(f"every thread of a block would run the {op.head} of its row")
        return [op for op in flat.body.ops if isinstance(op, TileStore)]

    def _reaching(self, flat: Kernel, reds: Sequence[Declared | TileStore]) -> Kernel:
        """An uncut row on the grid, whose checks of a value one thread holds each test a tile of one element.

        Each thread folds such a tile itself, so the verifier cannot prove the check's test alike in every thread, and
        a lane that left at once would strand its block at the barriers of the row's longer folds. A tile's check is
        deferred and its first copy records it, so the row reports its failure once."""
        held = [
            result
            for red in reds
            if not _is_row_local(red) and prod(_tile_shape(_operand(red))) <= SERIAL_ELEMENTS
            for result in red.results
        ]
        divergent = divergent_values(flat.body, held, block=True, workspaces=[w.ptr for w in flat.workspaces])
        builder = Builder(Ids(max_id(flat) + 1))
        with builder.region(flat.body.args) as made:
            for op in flat.body.ops:
                if guard(op) and op.cond in divergent:
                    self._tile_check(builder, op)
                else:
                    builder.emit(op)
        return replace(flat, body=made.region)

    @staticmethod
    def _tile_check(builder: Builder, check: If) -> None:
        """Emits what the failure of `check` reports, then its test as the check of a tile of one element."""
        for inner in check.then.ops:
            if isinstance(inner, Raise):
                with builder.at(inner.span):
                    builder.emit(TileRaise(inner.site, builder.fill(check.cond, (1,)), inner.values, deferred=True))
            else:
                builder.emit(inner)

    @staticmethod
    def is_apart(flat: Kernel, reds: Sequence[Declared | TileStore], shape: _Shape, context: Context) -> bool:
        """Whether each GROUP class row takes a group of lanes, where a thread a row would walk its row alone.

        Threads take many rows of at most `FOLDED_BYTES` that folds walk side by side: 100,000 sums of 100 halves took
        an M5 Ultra 11 us a thread a row and 17 a group a row, and a Thor 41 and 85. Of 100 singles they took 20 and
        19, and 184 and 158. They also take any row of up to `THREAD_VALUES`, or of a value a lane where groups do not
        share a block: 100,000 softmaxes of 16 halves took an M4 Pro 20 us so and 83 on groups, an R9700 7 and 34, and
        an Arc B70 23 and 53 (2026-12-25)."""
        _, n, machine = shape
        if n <= (THREAD_VALUES if machine.target.packs_groups else max(THREAD_VALUES, machine.group_width)):
            return False
        row, crowded = ChunkPass._walk(flat), crowding(machine.rows, machine.target) > 0
        folds = row.added == 1 and not row.again and not row.scans
        return not (crowded and folds and row.moved <= FOLDED_BYTES)

    @staticmethod
    def _blocked(flat: Kernel, context: Context, threads: int, why: str) -> Kernel:
        """`flat` in blocks of `threads`, for the reason `why`.

        The block keeps its threads where the call or the settings name them, or the body reads how many they are."""
        schedule = current_settings().schedule
        launch = context.geometry
        named = context.named and isinstance(launch, Blocks) and launch.threads is not None
        read = any(value_ in flat.launch.block for op in walk(flat.body) for value_ in op.operands())
        if named or read or schedule.tile_threads or schedule.element_threads or threads == context.threads:
            return flat
        builder = Builder(Ids(max_id(flat) + 1))
        with builder.region(flat.body.args) as made:
            chosen = builder.derived(why, threads, INDEX, name="row_threads")
            for op in flat.body.ops:
                builder.emit(op)
        return replace(flat, body=made.region, launch=Launch(flat.launch.grid, (chosen,)))

    def _pieces(self, flat: Kernel, reds: Sequence[Declared | TileStore], shape: _Shape) -> int:
        """The pieces of a row that threads walk, 0 where blocks take the rows.

        Threads take rows that lie beside one another, or that many others read (`RowReads`). One that scans holds its
        piece, of at most `SCANNED_ELEMENTS`."""
        row, n, machine = shape
        reads, walk_ = RowReads.of(flat, map(_operand, reds)), self._walk(flat)
        if not reads.lie_together(machine.rows, machine.target):
            return int(reads.exceed(machine.rows, machine.target) and not (walk_.scans and n > SCANNED_ELEMENTS))
        pieces = walk_.pieces(machine.target, machine.rows, n) if len(row) == 1 else 1
        return max(pieces, _ceil(n, SCANNED_ELEMENTS)) if pieces and walk_.scans else pieces

    def _pieced(
        self, flat: Kernel, reds: Sequence[Declared | TileStore], shape: _Shape, context: Context, pieces: int
    ) -> Kernel:
        """`flat` with a thread on each of the `pieces` of a row.

        A row in one piece stays with its thread in the loop as it was written (`Kept`)."""
        row, _, machine = shape
        if pieces == 1:
            raise Kept(f"threads that take one of its {machine.rows} rows each read what their neighbours read")
        self._chunkable(flat)
        self._reorderable(flat, machine.order)
        chunk = _ceil(row[0], pieces)
        plan = Plan(
            n=row[0],
            chunk=chunk,
            chunks=_ceil(row[0], chunk),
            rows=machine.rows,
            threads=machine.threads,
            held=machine.target.held(machine.threads),
            shape=row,
        )
        built = _Pieces(flat, plan, context).build()
        how = "a thread takes a piece of each row beside those of the neighbouring rows"
        return replace(built, decisions=(*built.decisions, Decision("chunks", ROWS_ON_GRID, how, reds[0].span)))

    def _crossing_row(self, reds: Sequence[Declared | TileStore]) -> tuple[int, ...]:
        """The one shape of the row, which its reductions across rows run over, or its stores where it has none.

        Each row-local tile shares its first axis.

        A shape of at most `SERIAL_ELEMENTS` is a tile one thread holds wherever its row runs (a row's one target
        beside its logits), so it is no second shape beside a longer one."""
        crossing = [red for red in reds if not _is_row_local(red)]
        lengths = {self._row(red) for red in crossing}
        lengths = {shape for shape in lengths if prod(shape) > SERIAL_ELEMENTS} or lengths
        if len(lengths) != 1:
            raise Kept(f"its reductions across rows run over {len(lengths)} shapes ({sorted(lengths)}), not one")
        row, local = lengths.pop(), [red for red in reds if _is_row_local(red)]
        if any(_tile_shape(_operand(red))[0] != row[0] for red in local):
            raise Kept("a reduction along its rows reads a tile of another row count than the cut")
        if local and any(self._row(red) != row for red in crossing):
            raise Kept("a short fold beside it may read the total of each of its rows, which no cut splits")
        return row

    def _shape(self, kernel: Kernel, context: Context, reds: Sequence[Declared | TileStore]) -> _Shape:
        """The row the crossing reductions run over, the elements of the largest tile, and the machine."""
        row = self._crossing_row(reds)
        order = kernel.contract.reduction_order if kernel.contract is not None else ReductionOrder.ROUTINE
        if any(self._constant(kernel, extent) != 1 for extent in kernel.launch.grid[1:]):
            raise Kept("its grid has more than one axis of blocks")
        work = max([prod(row), *(prod(_tile_shape(_operand(red))) for red in reds if _is_row_local(red))])
        rows = self._row_count(kernel, context.target)
        return row, work, Machine(target=context.target, threads=context.threads, order=order, rows=rows)

    def _row_count(self, kernel: Kernel, target: Target) -> int:
        """The rows the plan counts on: a constant, or the lower bound of a runtime count's bucket."""
        if constant := self._constant(kernel, kernel.launch.grid[0]):
            return constant
        if self.scalars is None:
            return 1
        try:
            count = int(evaluate(kernel, kernel.launch.grid[0], self.scalars))
        except ValueError as unevaluable:
            raise Refusal("chunks", f"the row count of the grid cannot be read on the host: {unevaluable}") from None
        return row_bucket(count, target)

    @staticmethod
    def _checked(built: Kernel) -> None:
        """A cut row keeps its checks (an `if` that fails), and a later phase tests what it read back from the
        workspace."""
        divergent = divergent_values(built.body, (), block=True, workspaces=[w.ptr for w in built.workspaces])
        for op in built.body.ops:
            if guard(op) and op.cond in divergent:
                line = op.span.line if op.span is not None else 0
                raise Kept(
                    f"its check at line {line} tests a value the verifier cannot prove the same in every thread of a "
                    "block"
                )

    @staticmethod
    def _staged(reds: Sequence[Declared | TileStore], budget: int) -> int:
        """The fewest chunks that let each scan along a row stage its chunk in half the block's shared memory: `tiles`
        stages a scan's operand whole, so a longer row is cut however many rows fill the device. Bytes count at least
        4 an element, the accumulator a narrow scan widens to."""
        scans = (red for red in reds if isinstance(red, TileScan) and not _is_row_local(red))
        return max(
            (_ceil(prod(_tile_shape(red.x)) * max(4, element(red.x.type).bits // 8), budget // 2) for red in scans),
            default=1,
        )

    def _cut(self, kernel: Kernel, row: tuple[int, ...], work: int, machine: Machine, least: int = 1) -> Plan:
        """The plan that cuts a row into chunks along its first axis, at least `least` of them."""
        wanted = max(self._walk(kernel).chunks(machine.target, machine.rows, work, machine.threads), least)
        self._chunkable(kernel)
        self._reorderable(kernel, machine.order)
        threads, first = machine.threads, row[0]
        chunk = _ceil(_ceil(first, wanted), threads) * threads if len(row) == 1 else _ceil(first, min(wanted, first))
        return Plan(
            n=first,
            chunk=chunk,
            chunks=_ceil(first, chunk),
            rows=machine.rows,
            threads=threads,
            held=machine.target.held(machine.threads),
            shape=row,
        )

    def _streamed(
        self, kernel: Kernel, row: tuple[int, ...], reds: Sequence[Declared | TileStore], machine: Machine
    ) -> Plan:
        """The plan that scans a BLOCK class row in chunks of `STREAMED` elements a lane, one after another.

        Every reduction of the row is a scan the same way along it, and the row is longer than two chunks, so staging
        it whole would take the shared memory that keeps other blocks on the multiprocessor.
        """
        chunk = machine.threads * STREAMED
        if len(row) != 1 or row[0] <= 2 * chunk:
            raise Kept(f"its row of {prod(row)} elements is no longer than two chunks of {chunk}")
        if any(_is_row_local(red) or not isinstance(red, TileScan) for red in reds):
            raise Kept("it reduces its row, which needs the whole row before any element is stored")
        self._chunkable(kernel)
        self._reorderable(kernel, machine.order)
        return Plan(
            n=row[0],
            chunk=chunk,
            chunks=_ceil(row[0], chunk),
            rows=machine.rows,
            threads=machine.threads,
            held=machine.target.held(machine.threads),
            shape=row,
        )

    @staticmethod
    def _chunkable(kernel: Kernel) -> None:
        """Every operation at the top level of the body has a chunked form."""
        for op in kernel.body.ops:
            if not _cloneable(op):
                name = op.name if isinstance(op, Intrinsic) else op.head
                raise Kept(f"{name} at the top level of the body has no chunked form")

    @staticmethod
    def _reorderable(kernel: Kernel, order: ReductionOrder) -> None:
        """A contract that pins how a float add or product folds keeps its row whole, since chunks reorder the fold."""
        for red in (op for op in kernel.body.ops if is_declared(op) and not _is_row_local(op)):
            if order is not ReductionOrder.ROUTINE and red.op in ORDERED and element(_operand(red).type).is_float:
                raise Kept(f"the {order} order of its contract fixes how a float {red.op} folds, and chunks reorder it")

    @staticmethod
    def _row(red: Declared | TileStore) -> tuple[int, ...]:
        """The shape `red` runs over: that of the tile it stores, or of the one it folds."""
        return _tile_shape(red.value) if isinstance(red, TileStore) else ChunkPass._folded_row(red)

    @staticmethod
    def _folded_row(red: Declared) -> tuple[int, ...]:
        """The shape of the tile that `red` folds or scans whole."""
        shape, axes = _tile_shape(red.x), _axes(red)
        if not shape or axes != tuple(range(len(shape))):
            raise Kept(
                f"{red.head} over axes {list(axes)} of {red.x.type} has no chunked form; one over every axis has"
            )
        return shape

    @staticmethod
    def _constant(kernel: Kernel, value_: Value) -> int | None:
        found = next((op for op in kernel.body.ops if value_ in op.results), None)
        return int(found.value) if isinstance(found, Const) and isinstance(found.value, int | bool) else None


@node
class _Reduction:
    """One declared reduction or scan of the kernel, and the workspace that its partials go to."""

    op: Declared
    partials: Value
    dtype: Dtype
    level: int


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
        return _fold_levels(self.kernel.body)

    @cached_property
    def stores(self) -> list[TileStore | Store | If | TileRaise]:
        """The row's effects, in order: its stores and its checks."""
        stores = [op for op in self.kernel.body.ops if isinstance(op, (*EFFECTS, TileRaise)) or guard(op)]
        if not any(isinstance(op, EFFECTS) for op in stores):
            raise Kept("it stores nothing from the reductions")
        return stores

    def _of_rows(self, phase: int, needed: Sequence[_Reduction]) -> bool:
        """Whether `phase` works on whole rows only: it publishes no partial, and each of its effects is the store of
        one element, which the first chunk of a row makes. Such a phase needs one block a row, not one a chunk."""
        mine = [store for store in self.stores if self.levels.get(_anchor(store), 0) == phase]
        return all(isinstance(store, Store) for store in mine) and not any(red.level == phase for red in needed)

    def build(self) -> Kernel:
        plan, b = self.plan, self.builder
        needed = self._needed()
        self._check_rereads(needed)
        with b.region() as scope:
            rows = self._clone_value(self.kernel.launch.grid[0])
            block = tuple(self._clone_value(extent) for extent in self.kernel.launch.block)
            count = b.mul(rows, b.const(plan.chunks, rows.type), name="partials")
            grid = (self._across(rows), b.const(plan.chunks, INDEX, name="chunks"))
            last = max(self.levels.get(_anchor(s), 0) for s in self.stores)
            for phase in range(last + 1):
                self._emit(phase, needed, rows)
                if phase < last:
                    b.emit(Barrier(BarrierScope.DEVICE, attrs=FIRST_PART if self._of_rows(phase + 1, needed) else ()))
        partials = f"{', '.join(self._names(needed))} partials in the workspace, grid barrier between them"
        why = (
            f"{' x '.join(map(str, plan.shape))} elements a row over {plan.rows} rows: {plan.chunks} chunks of "
            f"{plan.chunk} along its first axis (the device runs {plan.held} blocks of {plan.threads} threads), "
            f"{f'{last + 1} phases ({partials})' if last else 'one phase'}"
        )
        decisions = (*self.kernel.decisions, Decision("chunks", "cut the long axis", why, self.stores[0].span))
        return replace(
            self.kernel,
            body=scope.region,
            launch=Launch(grid, block),
            workspaces=(*self.kernel.workspaces, *(Workspace(red.partials, count) for red in needed)),
            decisions=decisions,
        )

    def _across(self, rows: Value) -> Value:
        """The blocks that take the first chunk of every row: one a row."""
        return rows

    def _emit(self, number: int, needed: list[_Reduction], rows: Value) -> None:
        """Emits the phase `number` of the launch, whose `rows` the grid counts."""
        _Phase(self, number, needed).emit()

    def _check_rereads(self, needed: Sequence[_Reduction]) -> None:
        """Refuses a row whose later phase would load what the row has stored by then.

        A phase loads anew all that it computes from, so a tensor that the row stores as well is loaded only in place,
        for its one store and for the reductions of the phases up to it."""
        stores = [op for op in self.stores if isinstance(op, Store | TileStore)]
        for op in (*self.stores, *(red.op for red in needed)):
            for load in self.loaded(op):
                over = [store for store in stores if self._tensor(store) == self._tensor(load)]
                if any(self._is_late(op, load, store) for store in over):
                    raise Kept(f"it loads and stores {self._tensor(load)}, which a later phase would read changed")

    def _is_late(self, op: Op, load: Load | TileLoad, store: Store | TileStore) -> bool:
        """Whether a phase that loads `load` for `op` may find there what `store` has stored.

        The thread that stores one element loads it for that itself, before."""
        if isinstance(load, Load) and isinstance(store, Store) and op is store:
            same = Trips(self.kernel).same
            return store.ptr != load.ptr or same.get(store.index, store.index) != same.get(load.index, load.index)
        if not isinstance(load, TileLoad) or not isinstance(store, TileStore) or tile_place(load) != tile_place(store):
            return True
        first = next(each for each in self.kernel.body.ops if each is load or each is store)
        level = self.levels.get(_operand(op), 0) if is_declared(op) else None
        return first is store or (op is not store and (level is None or level > self.levels.get(store.value, 0)))

    def loaded(self, op: Op) -> list[Load | TileLoad]:
        """The loads a phase makes for `op`: all it computes from, up to a reduction whose partials it joins."""
        found: list[Load | TileLoad] = []
        seen: set[Value] = set()
        pending = [*op.operands(), *(v for region in op.regions() for inner in walk(region) for v in inner.operands())]
        while pending:
            value_ = pending.pop()
            made = self.defs.get(value_)
            if made is None or value_ in seen:
                continue
            seen.add(value_)
            if isinstance(made, Load | TileLoad):
                found.append(made)
            if not isinstance(made, TileReduce) or _is_row_local(made):
                pending += made.operands()
        return found

    def _tensor(self, op: Load | Store | TileLoad | TileStore) -> Value | None:
        """The tensor that `op` loads from or stores into."""
        return tensor_of(op.view if isinstance(op, TileLoad | TileStore) else op.ptr, self.defs)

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
            op for op in self.kernel.body.ops if is_declared(op) and not _is_row_local(op) and op.results[0] in reached
        ]
        result: list[_Reduction] = []
        for number, op in enumerate(found):
            dtype = accumulator(element(op.x.type), op.op)
            partials = self.builder.value(PtrType(Space.GLOBAL, dtype), f"partials{number}")
            result.append(_Reduction(op, partials, dtype, self.levels[op.x]))
        return result

    def _names(self, needed: list[_Reduction]) -> list[str]:
        return [f"{red.op.head} {red.op.op}" for red in needed]

    def _clone_value(self, value_: Value) -> Value:
        return _Phase(self, -1, []).value(value_)


class _Pieces(_Phases):
    """Builds the chunked kernel of rows that lie beside one another in memory, each chunk on a thread.

    The threads of a group take neighbouring rows, so they read the same lines of memory together, where a block a chunk
    reads a line for each element. 3,000 sums of 5,120 halves took an RTX 5080 212 us with a block a row, 31 with a
    thread a row and 11 with 32 threads a row (2026-12-25)."""

    def _across(self, rows: Value) -> Value:
        b, threads = self.builder, self.plan.threads
        return b.div(b.add(rows, b.const(threads - 1, rows.type)), b.const(threads, rows.type), name="row_blocks")

    def _emit(self, number: int, needed: list[_Reduction], rows: Value) -> None:
        """Emits the phase as an `items` loop, in which each thread of the blocks along x takes a row."""
        b, threads = self.builder, self.builder.const(self.plan.threads, INDEX)
        first = b.add(b.mul(b.index(IndexKind.BLOCK_ID, Axis.X), threads), b.index(IndexKind.THREAD_RANK))
        stride = b.mul(b.index(IndexKind.GRID_DIM, Axis.X), threads)
        count = rows if rows.type == INDEX else b.cast(rows, INDEX)
        place, row = b.value(INDEX), b.value(INDEX, "row")
        with b.region((place,)) as test:
            b.emit(Condition(b.binary(Arith.LT, place, count), (place,)))
        with b.region((row,)) as body:
            _Piece(self, number, needed, row, count).emit()
            b.yield_(b.add(row, stride))
        b.emit(While((first,), test.region, body.region, results=(b.value(INDEX),), attrs=(("items", "row"),)))


class _Serial(_Phases):
    """Builds a block a row that scans its row in chunks in turn: a loop over the chunks loads each, scans it, joins it
    with the total of the chunks before it, stores it and carries the new total, so the block stages one chunk where the
    whole row would hold the shared memory that keeps other blocks on the multiprocessor."""

    def build(self) -> Kernel:
        plan, b = self.plan, self.builder
        needed = self._needed()
        self._check_rereads(needed)
        with b.region() as scope:
            launch = Launch(
                tuple(self._clone_value(extent) for extent in self.kernel.launch.grid),
                tuple(self._clone_value(extent) for extent in self.kernel.launch.block),
            )
            inits = tuple(identity(b, red.op.op, red.dtype) for red in needed)
            stop = b.const(plan.chunks, INDEX)
            with b.for_(Level.SERIAL, b.const(0, INDEX), stop, inits=inits, name="chunk") as loop:
                chunk = _Chunk(self, loop.index, needed, loop.carried)
                chunk.emit()
                loop.yield_(*(chunk.total(red) for red in needed))
        why = (
            f"{plan.n} elements a row in {plan.chunks} chunks of {plan.chunk} in turn, each joined with the total of "
            f"the chunks before it ({', '.join(self._names(needed))})"
        )
        decisions = (*self.kernel.decisions, Decision("chunks", "scan the row in chunks", why, self.stores[0].span))
        return replace(self.kernel, body=scope.region, launch=launch, decisions=decisions)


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
        chunk = self._within(red.op)
        partial = self._total(red.op.op, chunk if red.op.op is CombineOp.COUNT else self._convert(chunk, red.dtype))
        base, stride = self._slots()
        slot = b.add(base, b.mul(self.part, stride))
        if (leads := self._leads()) is None:
            b.store(red.partials, slot, partial)
            return
        with b.if_(leads) as lead, lead.then():
            b.store(red.partials, slot, partial)

    def _within(self, op: Declared) -> Value:
        """The chunk of what `op` folds, in which an element past the end of the row counts as nothing.

        A load of the row ends with it. A tile that is only counted, as `sum(j % 7 for j in range(27000))`, does not."""
        b, plan, chunk = self.b, self.plan, self.value(op.x)
        loads = [each.results[0].type for each in self.owner.loaded(op) if isinstance(each, TileLoad)]
        if plan.chunk * plan.chunks == plan.n or any(self._cut(each) != each for each in loads):
            return chunk
        if op.op is CombineOp.COUNT:
            raise Kept("it counts the elements of a row that no load ends")
        shape, dtype = _tile_shape(chunk), element(INDEX)
        left = b.sub(b.const(plan.n, INDEX), b.mul(self.part, b.const(plan.chunk, INDEX)))
        inside = b.binary(Arith.LT, b.arange(0, shape, dtype=dtype), b.fill(left, shape))
        return b.select(inside, chunk, b.fill(identity(b, op.op, element(chunk.type)), shape))

    def _slots(self) -> tuple[Value, Value]:
        """The place of the row's first partial in the workspace, and the steps between two of them."""
        b, chunks = self.b, self.b.const(self.plan.chunks, INDEX)
        return b.mul(self.row, chunks), b.const(1, INDEX)

    def _leads(self) -> Value | None:
        """Whether this thread stores for its chunk, None where a chunk has no other."""
        return self.b.binary(Arith.EQ, self.b.index(IndexKind.THREAD_RANK), self.b.const(0, INDEX))

    def _total(self, op: CombineOp, tile: Value) -> Value:
        """Every element of `tile` folded by `op` into one number."""
        return self.b.tile_reduce(op, tile, range(len(_tile_shape(tile))))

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
            case TileReduce() | TileScan() if (red := self._reduction(op)) is not None:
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
        it would not exist outside), then the branch records the failure the source's raises. It is deferred: the
        cut puts the barriers of later folds after a row's checks, which a lane that fails must still reach."""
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
                    with b.at(inner.span):
                        b.raise_(inner.site, *map(self.value, inner.values), deferred=True)
                else:
                    self._commit(inner, inner.map_operands(self.value))

    def _once(self, op: Store) -> None:
        """A scalar store of a value every chunk of the row holds alike (a row's total): one thread of the row's first
        chunk writes it, so the row is stored once, not once a chunk."""
        b = self.b
        mapped = op.map_operands(self.value)
        leads, chunk = self._leads(), b.binary(Arith.EQ, self.part, b.const(0, INDEX))
        with b.if_(chunk if leads is None else b.binary(Arith.LAND, leads, chunk)) as only, only.then():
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
            return TileType(type_.dtype, (self.plan.chunk, *type_.shape[1:]))
        return type_

    def _arange(self, op: Arange) -> None:
        """The counting tile of the chunk."""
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
        if bounds[axis] is None and plan.chunk * plan.chunks != plan.n:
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

    def _join(self, red: _Reduction) -> None:
        """The value of a reduction or scan of an earlier phase: the fold of every partial, or the scan of the chunk
        joined with the partials of the chunks before it."""
        b, op = self.b, red.op
        original = op.results[0]
        result = element(original.type)
        if isinstance(op, TileReduce):
            total = self._convert(self._fold(red.partials, op.op), result)
            self.env[original] = b.fill(total, shape) if (shape := _tile_shape(original)) else total
            return
        chunk = self._convert(self._within(op), red.dtype)
        scanned = b.value(chunk.type, original.name)
        b.emit(replace(op, x=chunk, results=(scanned,)))
        carry = b.fill(self._carry(red), (self.plan.chunk,))
        self.env[original] = self._convert(combine(b, op.op, carry, scanned), result)

    def _convert(self, x: Value, dtype: Dtype) -> Value:
        """`x` as `dtype`: itself when it already is, else its conversion."""
        return x if element(x.type) == dtype else self.b.cast(x, with_dtype(x.type, dtype))

    def _fold(self, partials: Value, op: CombineOp) -> Value:
        """The partials of every chunk of the row combined by `op`, folded by the block as one tile."""
        return self._total(CombineOp.ADD if op is CombineOp.COUNT else op, self._partials(partials))

    def _partials(self, partials: Value) -> Value:
        """The partials of the row's chunks as one tile.

        A loop of each thread over the chunks is as many loads again as the row has elements, and took a running sum
        of 1,000,000 values an RTX 4090 26 ns a chunk (2026-12-25)."""
        b, chunks = self.b, self.plan.chunks
        base, stride = self._slots()
        view = b.make_view(partials, (b.const(chunks, INDEX),), (stride,), base)
        return b.tile_load(view, (b.const(0, INDEX),), (chunks,))

    def _carry(self, red: _Reduction) -> Value:
        """The combined partials of the chunks a scan starts after: those before this chunk.

        The block folds them as one tile, in which every other chunk counts as the operator's identity."""
        b, chunks = self.b, self.plan.chunks
        place, part = b.arange(0, (chunks,), dtype=element(INDEX)), b.fill(self.part, (chunks,))
        counted = b.binary(Arith.LT, place, part)
        neutral = b.fill(identity(b, red.op.op, red.dtype), (chunks,))
        return self._total(red.op.op, b.select(counted, self._partials(red.partials), neutral))


class _Piece(_Phase):
    """One phase of a thread that takes chunks of the row `row` of `count`, whose partials lie beside those of the
    neighbouring rows."""

    def __init__(self, owner: _Pieces, number: int, needed: list[_Reduction], row: Value, count: Value) -> None:
        super().__init__(owner, number, needed)
        self._row = row
        self.count = count

    def _leads(self) -> None:
        return None

    def _rebuild(self, op: Op) -> None:
        """The index of a block along x is the row in the kernel that the chunks were cut from."""
        if isinstance(op, Index) and (op.kind, op.axis) == (IndexKind.BLOCK_ID, Axis.X):
            kind = op.results[0].type
            self.env[op.results[0]] = self.row if kind == INDEX else self.b.cast(self.row, kind)
            return
        super()._rebuild(op)

    def _slots(self) -> tuple[Value, Value]:
        return self.row, self.count


class _Chunk(_Phase):
    """One chunk of a row scanned in chunks in turn, each scan starting from the total the loop carries.

    `part` is the loop's chunk, and `carried` maps each scan's declared value to the total it starts from.
    """

    def __init__(self, owner: _Serial, part: Value, needed: list[_Reduction], carried: Sequence[Value]) -> None:
        super().__init__(owner, 0, needed)
        self._part = part
        self.carried = {red.op.results[0]: carry for red, carry in zip(needed, carried, strict=True)}

    def _carry(self, red: _Reduction) -> Value:
        return self.carried[red.op.results[0]]

    def emit(self) -> None:
        """Every store and check of the row, over this chunk."""
        for store in self.owner.stores:
            with self.b.at(store.span):
                self._rebuild(store)

    def total(self, red: _Reduction) -> Value:
        """The total of the chunks up to this one, which the next chunk starts from."""
        chunk = self._convert(self._within(red.op), red.dtype)
        return combine(self.b, red.op.op, self._carry(red), self._total(red.op.op, chunk))
