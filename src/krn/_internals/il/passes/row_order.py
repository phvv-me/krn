"""The order of a row's loads and stores once every thread of its block runs the row.

One thread used to run the row alone. In a block each lane takes its own elements of a tile, and every thread takes any
other element, so one thread could read what another has stored already, or store over what another has yet to read. A
barrier of the block goes between two such operations."""

from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from math import prod

from ..ops import (
    Atomic,
    Barrier,
    BarrierScope,
    Load,
    MakeView,
    Op,
    PtrAdd,
    Store,
    TileLoad,
    TileStore,
    is_declared,
    tile_place,
)
from ..regions import Region, walk
from ..size import SERIAL_ELEMENTS
from ..types import PtrType, Space, TileType
from ..values import Value
from .exceptions import Kept

ANY = "any thread"
EVERY = "every thread"
FIRST = "the first thread"

type _Taker = str | tuple


def tensor_of(value: Value, made: Mapping[Value, Op]) -> Value | None:
    """The tensor behind a view or a pointer, None for memory that only the block or the thread sees."""
    match made.get(value):
        case MakeView(ptr=ptr) | PtrAdd(ptr=ptr):
            return tensor_of(ptr, made)
    return value if isinstance(value.type, PtrType) and value.type.space is Space.GLOBAL else None


class RowOrder:
    """Puts the barriers into `row`, the operations of a kernel whose blocks each run one row.

    An element has a taker: the lane that its place in a tile gives it to, or any thread, every thread or the first."""

    def __init__(self, row: Sequence[Op]) -> None:
        self.row = row
        self.made = {result: op for op in walk(Region((), tuple(row))) for result in op.results}
        self.readers: defaultdict[Value, list[Op]] = defaultdict(list)
        for op in walk(Region((), tuple(row))):
            for load in self._loads(op):
                self.readers[load.results[0]].append(op)
        self.read: set[Value] = set()
        self.stored: defaultdict[Value, list[_Taker]] = defaultdict(list)

    def _check(self, held: Sequence[Op]) -> None:
        """Refuses a loop or a branch of the operations `held` that would need a barrier inside."""
        outside = self.read, self.stored
        self._forget()
        for op in (*held, *held):
            if self._clashes(op):
                raise Kept(
                    "a loop or a branch of its row reads what it stores, which every thread of a block would do again"
                )
            self._note(op)
        self.read, self.stored = outside

    def _clashes(self, op: Op) -> bool:
        """Whether another thread may take an element of `op` since the last barrier, and one of them stores it.

        A thread reads what it has stored itself, and every other thread stores alike, unless they store there twice."""
        tensor, taker, stores = self._taken(op)
        if tensor is None:
            return False
        others = self.stored[tensor]
        if stores:
            return tensor in self.read or any(other != taker for other in others)
        return others.count(EVERY) > 1 or any(other not in (EVERY, taker) for other in others)

    def _forget(self) -> None:
        self.read, self.stored = set(), defaultdict(list)

    def _is_reader(self, op: Op) -> bool:
        """Whether `op` reads its tiles where it stands, not hand them on to the operation that reads them."""
        made = any(isinstance(result.type, TileType) for result in op.results)
        return not made or bool(op.regions()) or is_declared(op)

    def _loads(self, op: Op) -> Iterator[TileLoad]:
        """The loads of the tiles that `op` reads where it stands."""
        pending = [*op.operands()] if self._is_reader(op) else []
        seen: set[Value] = set()
        while pending:
            value = pending.pop()
            made = self.made.get(value)
            if made is None or value in seen or not isinstance(value.type, TileType):
                continue
            seen.add(value)
            if isinstance(made, TileLoad):
                yield made
            elif not self._is_reader(made):
                pending += made.operands()

    def _note(self, op: Op) -> None:
        """Adds what `op` reads and stores, and forgets all of it at a barrier of the block."""
        if isinstance(op, Barrier) and op.scope is BarrierScope.BLOCK:
            self._forget()
        tensor, taker, stores = self._taken(op)
        if tensor is not None and stores:
            self.stored[tensor].append(taker)
        self.read |= self._reads(op)

    def _reads(self, op: Op) -> set[Value]:
        """The tensors that `op` reads and that another thread may store too early.

        A fold across the block has read its tile once any thread has its result, and a store that only replaces the
        elements it computes from reads no lane's but its own."""
        tensor, taker, _ = self._taken(op)
        found = {tensor} if isinstance(op, Load) else set()
        for load in self._loads(op):
            crosses = is_declared(op) and prod(load.extents) > SERIAL_ELEMENTS
            source, *_ = self._taken(load)
            if not crosses and (source, tile_place(load)) != (tensor, taker):
                found.add(source)
        return {each for each in found if each is not None}

    def _taken(self, op: Op) -> tuple[Value | None, _Taker, bool]:
        """The tensor `op` itself loads from or stores into, who takes its elements, and whether it stores them."""
        match op:
            case TileStore():
                return tensor_of(op.view, self.made), tile_place(op), True
            case TileLoad():
                place, readers = tile_place(op), self.readers[op.results[0]]
                kept = all(isinstance(each, TileStore) and tile_place(each) == place for each in readers)
                return tensor_of(op.view, self.made), place if kept else ANY, False
            case Load() | Store():
                return tensor_of(op.ptr, self.made), EVERY, isinstance(op, Store)
            case Atomic():
                return tensor_of(op.ptr, self.made), FIRST, True
        return None, ANY, False

    def ordered(self) -> list[Op]:
        """The row with its barriers. A loop or a branch whose own operations clash has no place for one."""
        done: list[Op] = []
        for op in self.row:
            held = [inner for region in op.regions() for inner in walk(region)]
            self._check(held)
            if any(map(self._clashes, (op, *held))):
                done.append(Barrier(BarrierScope.BLOCK))
                self._forget()
            done.append(op)
            for each in (op, *held):
                self._note(each)
        return done
