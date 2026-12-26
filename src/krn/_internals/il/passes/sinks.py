"""The updates of an element that many trips of a loop make, folded into one.

`for i, j in items(a): out[i] += a[i, j] * x[j]` has every thread add to an element that its neighbours add to as well,
and a device makes such updates one after another: 200,000 of them on 4 elements took an RTX 5080 256 us. The loop over
the `j` that no place names goes inside, around what it adds, and the element is updated once with the total."""

from collections.abc import Generator, Iterable, Sequence
from contextlib import contextmanager

from ....frontend.atomic import AtomicOp
from ..builder import Rewriter
from ..ops import Atomic, CombineOp, For, If, Op, Store, While
from ..regions import Kernel, Region, region_values, walk
from ..types import Level, element
from ..values import Value
from .chunks import pure
from .collectives import combine, identity
from .exceptions import Kept
from .joins import Join
from .trips import Changes, Trips, holds_update

UPDATES = {
    AtomicOp.ADD: Join(CombineOp.ADD),
    AtomicOp.MAX: Join(CombineOp.MAX),
    AtomicOp.MIN: Join(CombineOp.MIN),
    AtomicOp.SUB: Join(CombineOp.ADD, minus=True),
}


class _Sinking(Rewriter):
    """Rebuilds a kernel with one loop inside the updates that its trips made.

    env: the names that a trip has inside the fold being built, or a place outside it.
    trip: the operations of the loop so far that differ between its trips, None outside it."""

    @contextmanager
    def _names(self) -> Generator[None]:
        """Forget the names that the block gives once it ends."""
        held, self.env = self.env, {**self.env}
        yield
        self.env = held

    def __init__(self, trips: Trips, loop: For, changes: Changes) -> None:
        self.changes, self.loop, self.trips = changes, loop, trips
        self.counter, self.inside = loop.body.args[0], {*region_values(loop.body)}
        self.trip: tuple[Op, ...] | None = None

    def _clone(self, ops: Iterable[Op]) -> None:
        """Emit `ops` again under new names."""
        ops = tuple(ops)
        self.env |= {value: self.fresh(value) for value in region_values(Region((), ops))}
        for op in ops:
            self.builder.emit(op.remap(self.lookup))

    def _fold(self, op: Atomic | Store, branch: If | None = None) -> None:
        """Fold what each trip gives `op`, and update the element once."""
        b, loop, (join, _) = self.builder, self.loop, self.changes[op.index]
        bounds = map(self.lookup, (loop.start, loop.stop, loop.step))
        with b.at(op.span):
            first = identity(b, join.op, element(op.value.type))
            with self._names(), b.for_(Level.SERIAL, *bounds, inits=(first,)) as fold:
                self.bind(self.counter, fold.index)
                self._clone(self.trip or ())
                fold.yield_(self._joined(op, fold.carried[0], branch))
            with self._names():
                join.update(b, op.ptr, self._placed(op.index), fold.results[0])

    def _joined(self, op: Atomic | Store, total: Value, branch: If | None = None) -> Value:
        """`total` with what one trip gives `op`, which it does where the test of `branch` holds."""
        b, (join, value) = self.builder, self.changes[op.index]
        if branch is None:
            return combine(b, join.op, total, join.given(b, self.lookup(value), total.type))
        with b.if_(self.lookup(branch.cond), (total.type,)) as chosen:
            with chosen.then():
                earlier = branch.then.ops[: branch.then.ops.index(op)]
                self._clone(each for each in earlier if not holds_update(each))
                chosen.yield_(self._joined(op, total))
            with chosen.orelse():
                chosen.yield_(total)
        return chosen.results[0]

    def _placed(self, value: Value) -> Value:
        """`value`, which no trip changes, worked out again outside the loop from what stands there."""
        made = self.trips.made.get(value)
        if made is not None and value in self.inside and value not in self.env:
            for operand in made.operands():
                self._placed(operand)
            self._clone((made,))
        return self.lookup(value)

    def _sink(self, op: Op) -> None:
        """Emit the updates that `op` holds, each with the loop inside it."""
        match op:
            case Atomic() | Store():
                self._fold(op)
            case If() if self.trips.moves(op, self.loop):
                for update in [each for each in op.then if isinstance(each, Atomic | Store)]:
                    self._fold(update, op)
            case _:
                self.copy(op)

    def rewrite_region(self, region: Region, args: Sequence[Value] | None = None) -> Region:
        trip, made = self.trip, super().rewrite_region(region, args)
        self.trip = trip
        return made

    def visit(self, op: Op) -> None:
        """Rebuild an operation, which waits in `trip` where it differs between the trips of the loop."""
        if self.trip is None:
            return super().visit(op)
        if holds_update(op):
            return self._sink(op)
        trip = self.trip
        if op.results and not self.trips.moves(op, self.loop):
            self.trip = None
            self.copy(op)
        elif not op.terminator:
            trip = *trip, op
        self.trip = trip

    def visit_For(self, op: For) -> None:
        if op is not self.loop:
            return self.copy(op)
        self.trip = ()
        for each in op.body.ops:
            self.visit(each)
        self.trip = None


def _holds_back(trips: Trips, op: Op, loop: For) -> bool:
    """Whether `op`, which stands in `loop`, keeps it out of the updates there."""
    if isinstance(op, Atomic | Store) or not holds_update(op):
        return not (pure(op) or op.terminator or isinstance(op, Atomic | For | If | Store | While))
    inner = op.then if isinstance(op, If) and not op.orelse.ops else (op,)
    simple = all(pure(each) or isinstance(each, Atomic | Store) for each in inner)
    return bool(op.results) or (trips.moves(op, loop) and not simple)


def _sinkable(trips: Trips, loop: For) -> Changes | None:
    """What each update of `loop` does, where every trip makes the same ones and nothing else that lasts.

    None where a place moves with the loop, or a loop between the two does."""
    counter, inside = loop.body.args[0], [*walk(loop.body)]
    updates = [op for op in inside if isinstance(op, Atomic | Store)]
    held = loop.inits or loop.level is not Level.SERIAL or any(_holds_back(trips, op, loop) for op in inside)
    if not updates or held or any(trips.reads(op.index, counter) or trips.loads(op.index, inside) for op in updates):
        return None
    try:
        changes = trips.changes(loop)
    except Kept:
        return None
    atomics = [op for op in updates if isinstance(op, Atomic) and not trips.is_read(op.results[0])]
    changes |= {op.index: (UPDATES[op.op], op.value) for op in atomics if op.op in UPDATES}
    return changes if len(changes) == len({op.index for op in updates}) == len(updates) else None


def sunk(kernel: Kernel) -> Kernel:
    """`kernel` with every loop inside the updates that its trips made of the same elements.

    It is `kernel` itself where there was none."""
    trips = Trips(kernel)
    for loop in reversed([op for op in trips.ops if isinstance(op, For)]):
        if (changes := _sinkable(trips, loop)) is not None:
            return sunk(_Sinking(trips, loop, changes).run(kernel))
    return kernel
