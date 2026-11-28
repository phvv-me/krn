"""Which values of a legal kernel live across a block barrier.

A host thread suspends at a barrier and its function is entered again at the next one, so a value computed before the
barrier is not defined where the function resumes: it has to live in the thread's frame, as a stack slot. A value is
across a barrier when a barrier stands between its definition and a use, or when a loop that holds a barrier reads a
value defined outside the loop (the next trip resumes after the barrier too). Positions number the operations in the
order the printer prints them, so a nested region lies between the operation that owns it and the next one."""

from collections.abc import Iterator

from ....compiler.dtypes import Dtype
from ....compiler.narrow import is_narrow
from ..ops import Barrier, BarrierScope, Const, For, Op, While
from ..regions import Region
from ..values import Value


def computed(op: Const) -> bool:
    """Whether the printer computes the constant by instructions: a narrow float is the code of a float32, converted at
    its definition, so it is no literal that stands defined everywhere."""
    dtype = op.results[0].type
    return isinstance(dtype, Dtype) and is_narrow(dtype)


class _Positions:
    """The positions of definitions, uses, block barriers and loops of one region tree."""

    def __init__(self) -> None:
        self.at = 0
        self.defined: dict[Value, int] = {}
        self.used: list[tuple[Value, int]] = []
        self.barriers: list[int] = []
        self.loops: list[tuple[int, int]] = []  # the first and last position inside each loop
        self.constants: set[Value] = set()

    def tick(self) -> int:
        self.at += 1
        return self.at

    def region(self, region: Region) -> None:
        for argument in region.args:
            self.defined[argument] = self.tick()
        for op in region.ops:
            self.operation(op)

    def operation(self, op: Op) -> None:
        here = self.tick()
        self.used.extend((operand, here) for operand in op.operands())
        if isinstance(op, Barrier) and op.scope is BarrierScope.BLOCK:
            self.barriers.append(here)
        if isinstance(op, Const) and not computed(op):
            self.constants.update(op.results)
        inner = tuple(op.regions())
        if inner:
            first = self.at + 1
            if isinstance(op, For):  # the bound is read at the head of every trip, so it lies inside the loop
                self.used.append((op.stop, first))
            for region in inner:
                self.region(region)
            if isinstance(op, For | While):
                self.loops.append((first, self.at))
        for result in op.results:
            self.defined[result] = self.tick()


def crossing(body: Region) -> frozenset[Value]:
    """The values of `body` that a block barrier separates from one of their uses, which a suspending thread keeps in
    its frame."""
    positions = _Positions()
    positions.region(body)
    held = [loop for loop in positions.loops if any(loop[0] <= b <= loop[1] for b in positions.barriers)]
    found = set()
    for value, use in positions.used:
        if (definition := positions.defined.get(value)) is None or value in positions.constants:
            continue  # a parameter or a literal is defined everywhere
        if any(definition < b < use for b in positions.barriers) or any(
            first <= use <= last and definition < first for first, last in held
        ):
            found.add(value)
    return frozenset(found)


def barriers_in(op: Op) -> Iterator[Barrier]:
    """The block barriers inside the regions of `op`."""
    for region in op.regions():
        for inner in region.ops:
            if isinstance(inner, Barrier) and inner.scope is BarrierScope.BLOCK:
                yield inner
            yield from barriers_in(inner)
