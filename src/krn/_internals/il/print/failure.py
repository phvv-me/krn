"""The failure of a lane in a legal kernel: `Raise(site, values)` records the site and its values in the lane's record
and sets the lane's flag, as today's printer does for a raise. A lane that failed earlier records nothing and takes no
exit, so the barriers it reaches stay those of the other lanes; its later stores and loads are held back. A check that
a barrier follows (Rule 5 of #error-barriers, `deferred_checks`) records and keeps going, and every other raise leaves
for the return block, which reports the record once.

A raise noted `("scope", "element")` inside a loop over a thread's elements fails the one element its index names
(ruling 7): the element is reported at once, and a failed bit per register of the loop, which every loop of the same
trip count reads (`Failure.in_element`), holds back that element's later work and no other element's."""

from collections.abc import Mapping, Sequence

from ....compiler.ir import Chain, Raise
from ....compiler.ir import Kernel as IrKernel
from ....compiler.lanes import Layout, LayoutKind
from ....compiler.validity import walk
from ....exceptions.program import ProgramErrors
from ....exceptions.sites import RaiseSite
from ...nvvm.coordinates import Coordinates
from ...nvvm.failure import ANY, BUFFER, FLAG, MASKED, NO_ITEM, RECORD, RETURN, Failure
from ...nvvm.record import REPORT, TYPE
from ...records.envelope import HAS_CLASS, SUPPRESS_CONTEXT
from ..ops import Const, For, Op
from ..ops import Raise as IlRaise
from ..regions import Kernel
from ..regions import walk as walk_ops
from ..types import Level
from ..values import ConstValue, Value
from .function import SsaFunction
from .operand import Operand


def frame_of(registers: int) -> Layout:
    """The frame of the loops over `registers` elements of a thread: one failed bit a register, shared by every loop of
    that trip count, as the loops over one tile share the bits of its layout."""
    return Layout(shape=(registers,), lanes=1, registers=registers, kind=LayoutKind.BLOCKED)


class LaneFailure(Failure):
    """The failure state of one legal kernel whose origin names its raise sites."""

    def __init__(self, function: SsaFunction, origin: IrKernel, errors: ProgramErrors, trips: Sequence[int]) -> None:
        """`trips` are the trip counts of the loops that hold a raise failing one element (`element_trips`): each gets
        its array of failed bits as the failure is made, before any loop is printed, so that a statement over the same
        elements that comes first in the kernel still reads the bits of a raise that follows."""
        self.frames = {count: frame_of(count) for count in sorted(set(trips))}
        super().__init__(function, errors.slots, frozenset(), tuple(self.frames.values()))
        self.sites = errors.sites
        self.chains = {stmt.site.id: stmt.chain for stmt in walk(origin.body) if isinstance(stmt, Raise)}

    def fail(
        self, site_id: int, operands: Sequence[Operand], item: str | None, *, deferred: bool, element: bool = False
    ) -> None:
        """Records the failure at `site_id` with the values `operands` (and the `item` of an `items` loop, when the
        raise names one). An immediate failure then leaves for the return block, unless the lane failed already, and
        the open block after it is the one that lane goes on in; a deferred one records and goes on. An `element`
        failure is reported at once and fails the element the enclosing loop is at."""
        f, site = self.function, self.sites[site_id]
        if element:
            self._element(site, operands, item)
            return
        running, held = f.label("raise.record"), f.label("raise.held")
        if not deferred:
            f.emit(f"br i1 {self.failed()}, label %{held}, label %{running}")
            f.open(running)
        self._record_site(site, operands, item)
        if not deferred:
            f.emit(f"br label %{RETURN}")
            f.open(held)

    def _record_site(self, site: RaiseSite, operands: Sequence[Operand], item: str | None) -> None:
        """Builds the record of `site` and sets the flag, unless the lane has failed already."""
        f = self.function
        writing, done = f.label("record.write"), f.label("record.done")
        f.emit(f"br i1 {self.failed()}, label %{done}, label %{writing}")
        f.open(writing)
        self._write(site, operands, item)
        f.store(FLAG, "true")
        f.emit(f"br label %{done}")
        f.open(done)

    def _element(self, site: RaiseSite, operands: Sequence[Operand], item: str | None) -> None:
        """Reports one failing element of a masked raise and marks the lane failed from the element's point: inside
        `in_element` that is the element's bit, and outside it the lane's whole flag."""
        f = self.function
        writing, done = f.label("element.write"), f.label("element.done")
        f.emit(f"br i1 {self.failed()}, label %{done}, label %{writing}")
        f.open(writing)
        record = self._write(site, operands, item)
        coordinates = Coordinates(f)
        block = coordinates.value("grid.block_rank", None)
        thread = coordinates.value("block.thread_rank", None)
        f.emit(
            f"call void @{REPORT}({self._buffer_type()} %{BUFFER}, {self._record_type()} {record}, i32 {block}, "
            f"i32 {thread})"
        )
        f.store(MASKED, "true")
        f.store(ANY, "true")
        f.emit(f"br label %{done}")
        f.open(done)

    def _write(self, site: RaiseSite, operands: Sequence[Operand], item: str | None) -> str:
        """Writes the record of `site` into the lane's record slot and returns the slot."""
        f = self.function
        words = [self._word(tag, o.text, o.dtype, None) for tag, o in zip(site.kinds, operands, strict=True)]
        record = f"%{RECORD}.slot"
        chain = self.chains.get(site.id, Chain.CONTEXT)
        flags = HAS_CLASS | (SUPPRESS_CONTEXT if chain is Chain.NONE else 0)
        f.emit(f"store {TYPE} zeroinitializer, {self._record_type()} {record}")
        self._field(record, "class", "i16", site.class_id)
        self._field(record, "site", "i16", site.id)
        self._field(record, "flags", "i8", flags)
        self._field(record, "item", "i64", NO_ITEM if item is None else item)
        for position, word in enumerate(words):
            f.emit(f"store i64 {word}, {self.record.argument(f, record, position)}")
        return record


def is_element_raise(op: Op) -> bool:
    """Whether `op` is a raise that fails one element of the loop it stands in."""
    return isinstance(op, IlRaise) and ("scope", "element") in op.attrs


def trip_count(loop: For, constants: Mapping[Value, ConstValue]) -> int | None:
    """The trips of a loop whose bounds and step are constants, else None."""
    start, stop, step = (constants.get(value) for value in (loop.start, loop.stop, loop.step))
    if not (isinstance(start, int) and isinstance(stop, int) and isinstance(step, int)) or step <= 0:
        return None
    return max(0, -(-(stop - start) // step))


def element_trips(kernel: Kernel) -> list[int]:
    """The trip counts of the loops over a thread's elements that hold a raise failing one element, which the failure
    declares a frame for before the body is printed."""
    constants = {op.results[0]: op.value for op in walk_ops(kernel.body) if isinstance(op, Const)}
    return [
        count
        for loop in walk_ops(kernel.body)
        if isinstance(loop, For)
        and loop.level is Level.ELEMENTS
        and (count := trip_count(loop, constants))
        and any(is_element_raise(op) for op in walk_ops(loop.body))
    ]
