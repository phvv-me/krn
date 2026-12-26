"""The kernel whose threads divide the trips of its loops: in blocks, one a pass, or each on trips of its one loop."""

from dataclasses import replace

from ....compiler.ir import Op as Arith
from ...constants import ROWS_ON_GRID
from .. import ops
from ..builder import Builder, Rewriter
from ..regions import Decision, Kernel, Launch, Region, max_id
from ..types import INDEX, element
from ..values import Ids, Value
from .collectives import identity
from .item_passes import ItemPasses
from .share_costs import ShareCosts
from .trips import Changes, within


class Division(Rewriter):
    """Rebuilds a kernel with the trips of its loops divided among threads.

    among: the threads that divide a loop, None for those of the blocks of one pass.
    divided: whether the operations being rebuilt run on trips of a thread's own, not alike in every thread.
    met: the updates of elements that several passes reach.
    pieces: the blocks that divide the loops of a pass, each of which adds its own part to what the pass updates.
    rank: the place of a thread among those that divide a loop.
    read, stored: the tensors that the threads of a block reached since they last met."""

    rank: Value

    def __init__(self, kernel: Kernel, costs: ShareCosts, rows: ItemPasses, threads: int, pieces: int = 1) -> None:
        self.builder, self.env, self.kernel = Builder(Ids(max_id(kernel) + 1)), {}, kernel
        self.costs, self.pieces, self.rows, self.threads = costs, pieces, rows, threads
        self.among: Value | None = None
        self.changes: Changes = {}
        self.divided = False
        self.met = costs.divided[rows.loop.body.args[0]][0] if rows.loop is not None else {}
        self.read, self.stored = set[Value](), set[Value]()

    def _affect(self, op: ops.Atomic | ops.Store) -> None:
        """An atomic or a store, which is an update where trips or passes meet at its element.

        Only a value past the one that the element holds may move an extreme."""
        change = self.changes.get(op.index, self.met.get(op.index)) if isinstance(op, ops.Store) else None
        if change is None:
            return self.copy(op)
        b, place, (join, value) = self.builder, self.lookup(op.index), change
        given = join.given(b, self.lookup(value), op.value.type)
        if join.op is ops.CombineOp.ADD:
            return join.update(b, op.ptr, place, given)
        with b.if_(join.past(b, given, b.load(op.ptr, place))) as past, past.then():
            join.update(b, op.ptr, place, given)

    def _begun(self) -> Value:
        """Emit what every pass finds made, and the threads of a block."""
        for op in self.rows.before:
            self.copy(op)
        return self.builder.derived("the threads that share its loops", self.threads, INDEX, name="block_threads")

    def _dealt(self, loop: ops.For) -> ops.For:
        """`loop` for one thread, which takes every so many of its trips from the one of its rank on."""
        b, step = self.builder, self.lookup(loop.step)
        among = self.among or b.const(self.threads * self.pieces, INDEX)
        first = b.add(self.lookup(loop.start), b.mul(b.cast(self.rank, step.type), step))
        paces = b.mul(step, b.cast(among, step.type))
        forward = ("step_positive", (self.costs.trips.constant(loop.step) or 0) > 0)
        return replace(loop, start=first, stop=self.lookup(loop.stop), step=paces, attrs=(*loop.attrs, forward))

    def _launched(self, blocks: Value, block: Value, body: Region, why: str) -> Kernel:
        """The kernel with `body`, launched as `blocks` of the threads `block`."""
        rows, shared = Decision("chunks", ROWS_ON_GRID, why), str(len(self.costs.shared))
        loops = Decision("shares", "loops shared by the threads of a block", why, value=shared)
        decisions = (*self.kernel.decisions, rows, loops)
        return replace(self.kernel, body=body, launch=Launch((blocks,), (block,)), decisions=decisions)

    def _passes(self) -> Value:
        """How many passes run at once."""
        b, loop = self.builder, self.rows.loop
        if loop is None:
            return b.const(1, INDEX) if self.rows.count is None else b.cast(self.rows.count, INDEX)
        start, stop, step = map(self.lookup, (loop.start, loop.stop, loop.step))
        nothing, count = b.const(0, step.type), b.ceil_div(b.sub(stop, start), step)
        return b.cast(b.select(b.binary(Arith.GT, stop, start), count, nothing), INDEX, name="passes")

    def _share(self, op: ops.For) -> None:
        """A loop whose trips threads divide, and the totals that they join after it."""
        b, (changes, totals) = self.builder, self.costs.divided[op.body.args[0]]
        inits = tuple(identity(b, join.op, element(init.type)) for join, init in zip(totals, op.inits, strict=True))
        dealt = self._dealt(op)
        self.changes, self.divided = changes, True
        body, parts = self.rewrite_region(op.body), tuple(map(self.fresh, op.results))
        self.changes, self.divided = {}, False
        b.emit(replace(dealt, inits=inits, body=body, results=parts))
        for join, init, part, result in zip(totals, op.inits, parts, op.results, strict=True):
            self.bind(result, join.total(b, self.lookup(init), b.reduce(join.op, part, ops.CollectiveScope.BLOCK)))

    def _touched(self, op: ops.Op) -> tuple[set[Value], set[Value]]:
        """The tensors that an operation reads, and those that it stores into."""
        inside, views = [*within((op,))], self.costs.trips.tensors
        read = {each.ptr for each in inside if isinstance(each, ops.Load)}
        read |= {views[each.view] for each in inside if isinstance(each, ops.TileLoad)}
        stored = {each.ptr for each in inside if isinstance(each, ops.Atomic | ops.Store)}
        return read, stored | {views[each.view] for each in inside if isinstance(each, ops.TileStore)}

    def in_blocks(self) -> Kernel:
        """The kernel with a block for each pass, whose threads divide the trips of the shared loops alone."""
        b, rows = self.builder, self.rows
        with b.region(self.kernel.body.args) as made:
            block, pieces, place = self._begun(), b.const(self.pieces, INDEX), b.index(ops.IndexKind.BLOCK_ID)
            blocks = b.mul(self._passes(), pieces, name="blocks")
            self.rank = b.add(b.mul(b.mod(place, pieces), block), b.index(ops.IndexKind.THREAD_RANK))
            if rows.index is not None:
                named = b.cast(b.div(place, pieces), rows.index.type, name="pass")
                if rows.loop is not None:
                    named = b.add(self.lookup(rows.loop.start), b.mul(named, self.lookup(rows.loop.step)))
                self.bind(rows.index, named)
            for op in rows.body:
                self.visit(op)
        return self._launched(blocks, block, made.region, "a block takes each pass, and its threads share the loops")

    def over_grid(self, loop: ops.For) -> Kernel:
        """The kernel with a thread for each trip of `loop`, the one that it has."""
        b, why = self.builder, "a thread takes each trip of its one loop"
        with b.region(self.kernel.body.args) as made:
            block = self._begun()
            blocks = b.ceil_div(self._passes(), block, name="blocks")
            self.rank = b.add(b.mul(b.index(ops.IndexKind.BLOCK_ID), block), b.index(ops.IndexKind.THREAD_RANK))
            self.among = b.mul(blocks, block)
            self._share(loop)
        return self._launched(blocks, block, made.region, why)

    def visit(self, op: ops.Op) -> None:
        """Rebuild an operation, after the threads met where another may have to see what one stored."""
        if self.divided:
            return super().visit(op)
        read, stored = self._touched(op)
        if stored & (self.read | self.stored) or read & self.stored:
            self.builder.barrier()
            self.read, self.stored = set(), set()
        reached = self.read | read, self.stored | stored
        super().visit(op)
        self.read, self.stored = reached

    def visit_Atomic(self, op: ops.Atomic | ops.Store) -> None:
        """An effect, which the first thread has alone where all threads run it alike."""
        if self.divided:
            return self._affect(op)
        b, rank = self.builder, ops.IndexKind.THREAD_RANK
        with b.if_(b.eq(b.index(rank), b.const(0, INDEX))) as lead, lead.then():
            self._affect(op)

    def visit_For(self, op: ops.For) -> None:
        """A loop, which the threads share or run alike. They meet after each trip that stores."""
        if op.body.args[0] in self.costs.shared and not self.divided:
            return self._share(op)
        if self.divided or not self._touched(op)[1]:
            return self.copy(op)
        trip, end = op.body.ops, len(op.body.ops) - bool(op.inits)
        met = (*trip[:end], ops.Barrier(ops.BarrierScope.BLOCK), *trip[end:])
        self.copy(replace(op, body=replace(op.body, ops=met)))

    def visit_If(self, op: ops.If) -> None:
        """A branch, each arm of which begins with what the threads reached before it."""
        before = self.read, self.stored

        def arm(region: Region) -> Region:
            self.read, self.stored = before
            return self.rewrite_region(region)

        self.builder.emit(op.map_operands(self.lookup).map_regions(arm))

    visit_Store = visit_Atomic
