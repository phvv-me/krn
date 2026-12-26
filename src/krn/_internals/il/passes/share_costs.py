"""What it takes a thread to walk the loops of a kernel's passes, and what it takes a block that shares them."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from math import prod

from ....compiler.ir import Op as Arith
from ....facts.targets import Target
from ....frontend.atomic import AtomicOp
from ....hw.pace import Pace
from ...arithmetic import ceildiv
from ...constants import LINE_BYTES
from ..host import Host
from ..ops import Atomic, Binary, CombineOp, Const, For, If, Load, Op, Store, TileReduce, TileScan, TileStore
from ..regions import Kernel, Region, walk
from ..row_walk import device_time, trip_time
from ..types import TileType
from ..values import Value
from .exceptions import Kept
from .item_passes import ItemPasses
from .joins import Join
from .trips import Changes, Trips, handed, within

MEETING = 64


class ShareCosts:
    """What the loops of a pass take, in trips that one thread walks, and which loops the threads of a block share.

    divided: by its counter, what threads do that divide the trips of a loop, for each loop that they may divide.
    kept: why other loops stay in one thread.
    shared: the counters of the loops that the threads of a block divide."""

    def __init__(self, kernel: Kernel, scalars: Mapping[str, int | float], trips: Trips) -> None:
        self.divided: dict[Value, tuple[Changes, tuple[Join, ...]]] = {}
        self.host = Host(replace(kernel, body=Region((), (*walk(kernel.body),))), scalars)
        self.kept: list[str] = []
        self.shared: set[Value] = set()
        self.trips = trips

    def _count(self, loop: For) -> int:
        """The trips of `loop`, the counters around it being half way."""
        start, stop, step = map(self._number, (loop.start, loop.stop, loop.step))
        self.host.known[loop.body.args[0]] = (start + stop) // 2
        return max(0, ceildiv(stop - start, step))

    def _is_part(self, value: Value) -> bool:
        """Whether `value` is a sum from 0 of what shared loops add, of which blocks may make parts."""
        loop = self.trips.made.get(value)
        if not isinstance(loop, For):
            return False
        place, counter = loop.results.index(value), loop.body.args[0]
        first, last = map(self.trips.made.get, (loop.inits[place], handed(loop.body)[place]))
        if not isinstance(first, Const) or first.value != 0:
            return False
        if counter in self.shared:
            return self.divided[counter][1][place] == Join(CombineOp.ADD)
        if not isinstance(last, Binary) or last.op is not Arith.ADD or last.lhs != loop.body.args[place + 1]:
            return False
        return self._is_part(last.rhs)

    def _lines(self, ops: Iterable[Op], passes: int) -> int:
        """The lines of memory that the shared loops of `ops` move for one element each, over all `passes`."""
        return sum(
            min(passes * self.walked((loop,)), prod(map(self._number, self.trips.views[op.ptr].extents)))
            for loop in self._shared_loops(ops)
            for op in walk(loop.body)
            if isinstance(op, Load) and self.trips.strides(loop, op)
        )

    def _number(self, value: Value) -> int:
        """What `value` is in this launch."""
        try:
            return int(self.host.value(value))
        except ValueError:
            raise Kept("how many trips a loop of it runs is read on the device") from None

    def _shared_loops(self, ops: Iterable[Op]) -> list[For]:
        return [op for op in within(ops) if isinstance(op, For) and op.body.args[0] in self.shared]

    def _taken(self, loop: For, threads: int) -> int:
        """The trips of each thread in `loop`, whose trips they divide, or whose loops on each trip."""
        count, stores = self._count(loop), any(isinstance(op, Atomic | Store | TileStore) for op in loop.body)
        whole = count * (1 + self.walked(loop.body, threads) + MEETING * (stores and threads > 1))
        if threads > 1 and self.may_share(loop):
            divided = ceildiv(count, threads) * (1 + self.walked(loop.body)) + MEETING * bool(loop.inits)
            if divided <= whole:
                self.shared.add(loop.body.args[0])
                return divided
        return whole

    def _trips(self, op: Op, threads: int) -> int:
        match op:
            case For():
                return self._taken(op, threads)
            case If(then=then, orelse=orelse):
                return max(self.walked(then, threads), self.walked(orelse, threads))
            case TileReduce(x=Value(type=TileType(shape=shape))) | TileScan(x=Value(type=TileType(shape=shape))):
                return ceildiv(max(shape), threads) + MEETING * (threads > 1)
        return 0

    def adds_up(self, ops: Iterable[Op]) -> bool:
        """Whether `ops` only add sums of the shared loops to elements, which may take those sums in parts."""
        every, inside = [*within(ops)], [op for loop in self._shared_loops(ops) for op in walk(loop.body)]
        joins = [op for op in every if isinstance(op, Atomic) and op not in inside]
        stores = any(isinstance(op, Store | TileStore) for op in every)
        return not stores and all(op.op is AtomicOp.ADD and self._is_part(op.value) for op in joins)

    def may_share(self, loop: For) -> bool:
        """Whether threads may divide the trips of `loop`, which `divided` then holds."""
        try:
            self.divided[loop.body.args[0]] = self.trips.divided(loop)
        except Kept as kept:
            self.kept.append(str(kept))
            return False
        return True

    def passes(self, rows: ItemPasses) -> int:
        """How many passes run at once. What one takes is counted half way through them."""
        if rows.index is None:
            return 1
        count = self._number(rows.count) if rows.count is not None else self._count(rows.loop) if rows.loop else 1
        self.host.known[rows.index] = count // 2
        return count

    def pays(self, target: Target, ops: Sequence[Op], passes: int, threads: int) -> bool:
        """Whether blocks of `threads` that share the loops of `ops` end `passes` before threads do.

        A trip waits for memory. A block that takes elements apart in memory moves a line for each, where neighbouring
        threads would share it."""
        alone, together, pace = self.walked(ops), self.walked(ops, threads), Pace.of(target.arch)
        single = alone * trip_time(pace) * max(1, passes / target.thread_slots)
        blocks = together * trip_time(pace) * max(1, passes / target.held(threads))
        moved = device_time(pace, self._lines(ops, passes) * LINE_BYTES)
        return bool(self.shared) and max(blocks, moved) < single

    def walked(self, ops: Iterable[Op], threads: int = 1) -> int:
        """The trips of each of `threads` that run `ops` together.

        Where they are several, `shared` gains the loops that they divide."""
        return sum(self._trips(op, threads) for op in ops)
