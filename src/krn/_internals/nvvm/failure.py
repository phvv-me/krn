"""The failure state of an NVVM kernel that can fail: the record a failing lane builds, the flags that mark the lane as
failed, and the return block that reports the record once.

A raise or a failed check writes its record unless the lane has failed already, sets the flag, and branches to its
target: the return block, or the dispatch of the try region around it (`regions.Regions`). A deferred check (Rule 5 of
#error-barriers, `exits.deferred_checks`) does the same without branching, so the lane keeps reaching the kernel's
barriers, with its later stores and atomics suppressed, and leaves at the end. Every exit meets in the return block,
which passes the record to `_krn_report` when the flag is set.

A masked raise (a tile check) never branches. Each element it fails is reported at once, with the values of that
element, and the element is failed from then on through the MASKED flag, which holds back every later raise, store,
load and atomic of the lane while it works on that element. A lane that owns several elements of a tile keeps one bit
for each, in an array of its registers, which the entry block clears for the frame of every masked raise of the kernel
(`masked_raise_frames`): the loop over such a frame (`in_element`) loads the element's bit into MASKED on entering the
element, and stores it back on leaving, so the elements that did not fail go on, in every statement that deals the
same tile out to the lanes the same way, wherever it stands in the kernel. Any other statement, and the code between
element loops, holds the lane back as a whole, through the same flag, which then holds ANY: that an element of the
lane failed. The scalar record, which the return block reports, is never written after a masked element, so no record
is reported twice.
"""

from collections.abc import Callable, Sequence
from functools import partial
from typing import TYPE_CHECKING

from ...compiler.dtypes import Dtype
from ...compiler.ir import Chain, Kernel, Raise, TileType, Var
from ...compiler.lanes import Layout, lane_map
from ...compiler.validity import walk
from ...errors import Span
from ..dataclass import value
from ..records import Tag
from ..records.envelope import CAUSE_TRUNCATED, EXPLICIT_CAUSE, HAS_CAUSE, HAS_CLASS, SUPPRESS_CONTEXT
from .coordinates import Coordinates
from .dialect import Dialect
from .distribute import distributed_vars, in_place
from .function import Function
from .llvm_type import ScalarType
from .parameter import AirArgument, Parameter
from .record import REPORT, TYPE, ErrorRecord

if TYPE_CHECKING:
    from .scalars import Scalars

BUFFER = "krn.err"  # the launch's error buffer, the kernel's last parameter; its dot keeps a user parameter off it
BUFFER_SPACE = 1  # the address space of the launch's buffer, the same as its tensors'


def buffer_parameter(dialect: Dialect) -> Parameter:
    """The launch's error buffer as the kernel's last parameter: a global pointer on NVVM, a device buffer of bytes on
    AIR, whose metadata names it so Metal binds it."""
    air = AirArgument(type_name="uchar", space=BUFFER_SPACE, access="air.read_write") if dialect.typed else None
    return Parameter(type=dialect.pointer(BUFFER_SPACE), name=BUFFER, air=air)


FLAG = "krn.failed"  # the i1 that a failed lane sets when its scalar record is written, which the return block reports
MASKED = "krn.masked"  # the i1 that holds back the work the lane is at: the element it works on, else the lane
ANY = "krn.masked.any"  # the i1 that says some element of a masked raise has failed and been reported in this lane
RECORD = "krn.record"  # the lane's own record, built before it is reported
RETURN = "return"
NO_ITEM = -1  # the item of a record outside every `items` loop


@value
class Link:
    """A handled record that a raise may link as its cause: `source` names its local, `flag` the local of the flag that
    says it is pending (None when it always is), and `explicit` whether the raise says `from` it."""

    source: str
    flag: str | None = None
    explicit: bool = False


def masked_raise_frames(kernel: Kernel, lanes: int, sequential: bool) -> tuple[Layout | None, ...]:
    """The frame each masked raise of `kernel` runs the elements of its condition in, in the order of the raises: the
    layout that deals them to `lanes` lanes, or None for a condition that every lane computes whole. It is the frame the
    tile printer looks for (`Tiles._frame`), so the failed bits of every frame are declared before any statement reads
    them. `sequential` is the dialect's, as `distributed_vars` takes it."""
    distributed = distributed_vars(kernel.body, lanes, sequential)
    frames: list[Layout | None] = []
    for stmt in walk(kernel.body):
        if isinstance(stmt, Raise) and stmt.cond is not None:
            tile = stmt.cond.type
            assert isinstance(tile, TileType), "a masked raise has a tile condition"
            frames.append(lane_map(tile.layout, tile.shape, lanes) if in_place(stmt.cond, distributed) else None)
    return tuple(frames)


class Failure:
    """The failure state of one kernel, whose record holds `slots` argument words, and whose deferred checks are the
    raise sites `deferred` names. `frames` are those of its masked raises (`masked_raise_frames`), each of which gets
    an array of failed bits. Creating it declares the lane's record, flags and arrays, and clears them in the entry
    block."""

    def __init__(
        self, function: Function, slots: int, deferred: frozenset[int], frames: Sequence[Layout | None] = ()
    ) -> None:
        self.function = function
        self.record = ErrorRecord(slots, function.dialect)
        self.deferred = deferred
        self.masked_raises = bool(frames)  # whether the kernel has a masked raise, wherever it stands
        function.local(RECORD, TYPE)
        function.struct_bytes[TYPE] = self.record.size  # a host frame holds the record, so it needs its size
        function.local(FLAG, "i1")
        function.local(MASKED, "i1")
        function.local(ANY, "i1")
        function.store(FLAG, "false")
        function.store(MASKED, "false")
        function.store(ANY, "false")
        layouts = dict.fromkeys(frame for frame in frames if frame is not None)
        self._arrays = {frame: number for number, frame in enumerate(layouts)}
        self._scopes = 0  # the element loops of those frames the code being printed is inside of
        for frame in self._arrays:
            function.array(self._array(frame), "i1", frame.registers)
            function.counted(frame.registers, partial(self._set, frame, flag="false"))

    def failed(self) -> str:
        """Whether the lane has failed, by a scalar record of its own or by an element of a masked raise: from then on
        its stores, atomics, loads and raises are held back, for the element that failed when the lane works on one, and
        for the lane otherwise. A try region reads it on entry, so a lane that failed before it keeps its record, its
        handlers never match it, and its later raises record nothing."""
        return self.function.compute(f"or i1 {self.function.load(FLAG)}, {self.function.load(MASKED)}")

    def keeps(self, frame: Layout) -> bool:
        """Whether the lane keeps a failed bit for each element of `frame`, which a masked raise over it fills."""
        return frame in self._arrays

    def in_element(self, frame: Layout, register: str, body: Callable[[], None]) -> None:
        """Runs `body` for the element that `register` holds in `frame`, failed or held back as that element alone: the
        lane's flag takes the element's bit while `body` runs, and gives it the flag's value after, so a failure of the
        element is the element's. A frame that no masked raise runs over runs `body` as it is."""
        if not self.keeps(frame):
            body()
            return
        f, outer = self.function, self.function.load(MASKED)
        f.store(MASKED, f.compute(f"load i1, {f.element(self._array(frame), 'i1', register)}, align 1"))
        self._scopes += 1
        body()
        self._scopes -= 1
        self._set(frame, register, f.load(MASKED))
        f.store(MASKED, outer if self._scopes else f.load(ANY))

    def _array(self, frame: Layout) -> str:
        return f"krn.masked.{self._arrays[frame]}"

    def _set(self, frame: Layout, register: str, flag: str) -> None:
        """Stores the i1 `flag` as the failed bit of the element that `register` holds in `frame`."""
        f = self.function
        f.emit(f"store i1 {flag}, {f.element(self._array(frame), 'i1', register)}, align 1")

    def flagged(self) -> str:
        """Whether the lane's scalar record is pending. A masked element is reported already and is not pending, so a
        finally block restores this flag rather than `failed`, or the return block would report the element again."""
        return self.function.load(FLAG)

    def class_id(self) -> str:
        """The class id of the lane's record, loaded as an i16: what a try region's dispatch matches its handlers on."""
        pointer = self.record.field(self.function, f"%{RECORD}.slot", "class")
        return self.function.compute(f"load i16, {pointer}")

    def raise_(self, stmt: Raise, scalars: Scalars, item: Var | None, target: str, links: tuple[Link, ...]) -> None:
        """Records a raise or a failed check, then branches to `target` unless the check is deferred. A lane that has
        failed already holds the raise back: it records nothing and takes no exit, so the barriers
        it reaches stay those of the other lanes. `links` are the handled records the raise may link as its cause, the
        first live one wins."""
        if stmt.site.id in self.deferred:
            self._record(stmt, scalars, item, links)
            return
        running, held = self.function.label("raise.record"), self.function.label("raise.held")
        self.function.emit(f"br i1 {self.failed()}, label %{held}, label %{running}")
        self.function.open(running)
        self._record(stmt, scalars, item, links)
        self.function.emit(f"br label %{target}")
        self.function.open(held)

    def element(self, stmt: Raise, values: Sequence[str], item: Var | None) -> None:
        """Reports one failing element of a masked raise, with `values`, the LLVM operands of that element's values, and
        marks the lane failed. The record is built in the lane's record slot and copied out by the report."""
        record = f"%{RECORD}.slot"
        words = [
            self._word(tag, operand, expr.dtype, expr.span)
            for tag, operand, expr in zip(stmt.site.kinds, values, stmt.values, strict=True)
        ]
        self._fields(stmt, record, item, words)
        coordinates = Coordinates(self.function)
        block = coordinates.value("grid.block_rank", None)
        thread = coordinates.value("block.thread_rank", None)
        self.function.emit(
            f"call void @{REPORT}({self._buffer_type()} %{BUFFER}, {self._record_type()} {record}, i32 {block}, "
            f"i32 {thread})"
        )
        self.function.store(MASKED, "true")
        self.function.store(ANY, "true")

    def skip_if_failed(self, write: Callable[[], None]) -> None:
        """Runs `write` only in a lane that has not failed: a store, which a failed lane suppresses."""
        running, skipped = self.function.label("unfailed"), self.function.label("suppressed")
        self.function.emit(f"br i1 {self.failed()}, label %{skipped}, label %{running}")
        self.function.open(running)
        write()
        self.function.emit(f"br label %{skipped}")
        self.function.open(skipped)

    def value_unless_failed(self, llvm_type: str, zero: str, compute: Callable[[], str]) -> str:
        """The value `compute` gives in a lane that has not failed; a failed lane does not run it and takes `zero`."""
        running, skipped, joined = (self.function.label(name) for name in ("unfailed", "suppressed", "joined"))
        self.function.emit(f"br i1 {self.failed()}, label %{skipped}, label %{running}")
        self.function.open(running)
        value = compute()
        ran = self.function.here()
        self.function.emit(f"br label %{joined}")
        self.function.open(skipped)
        self.function.emit(f"br label %{joined}")
        self.function.open(joined)
        return self.function.compute(f"phi {llvm_type} [ {value}, %{ran} ], [ {zero}, %{skipped} ]")

    def finish(self) -> None:
        """Ends the kernel: the open block and every exit reach the return block, which reports a failed lane's scalar
        record once, through `_krn_report`, with the lane's block and thread ranks."""
        self.function.emit(f"br label %{RETURN}")
        self.function.open(RETURN)
        reporting, done = self.function.label("report"), self.function.label("done")
        self.function.emit(f"br i1 {self.function.load(FLAG)}, label %{reporting}, label %{done}")
        self.function.open(reporting)
        coordinates = Coordinates(self.function)
        block = coordinates.value("grid.block_rank", None)
        thread = coordinates.value("block.thread_rank", None)
        self.function.emit(
            f"call void @{REPORT}({self._buffer_type()} %{BUFFER}, {self._record_type()} %{RECORD}.slot, i32 {block}, "
            f"i32 {thread})"
        )
        self.function.emit(f"br label %{done}")
        self.function.open(done)

    def _record(self, stmt: Raise, scalars: Scalars, item: Var | None, links: tuple[Link, ...]) -> None:
        """Builds the record of `stmt` and sets the flag, unless the lane has failed already."""
        writing, done = self.function.label("record.write"), self.function.label("record.done")
        self.function.emit(f"br i1 {self.failed()}, label %{done}, label %{writing}")
        self.function.open(writing)
        self._fill(stmt, scalars, item, links)
        self.function.store(FLAG, "true")
        self.function.emit(f"br label %{done}")
        self.function.open(done)

    def _fill(self, stmt: Raise, scalars: Scalars, item: Var | None, links: tuple[Link, ...]) -> None:
        words = [
            self._word(tag, scalars.value(operand), operand.dtype, operand.span)
            for tag, operand in zip(stmt.site.kinds, stmt.values, strict=True)
        ]
        record = f"%{RECORD}.slot"
        flags = self._fields(stmt, record, item, words)
        self._link(record, flags, links, len(words))

    def _fields(self, stmt: Raise, record: str, item: Var | None, words: Sequence[str]) -> int:
        """Writes the record of `stmt`: its class, site, flags, item and the 64-bit words of its values.
        Returns the flags."""
        site = stmt.site
        flags = HAS_CLASS | (SUPPRESS_CONTEXT if stmt.chain is Chain.NONE else 0)
        self.function.emit(f"store {TYPE} zeroinitializer, {self._record_type()} {record}")
        self._field(record, "class", "i16", site.class_id)
        self._field(record, "site", "i16", site.id)
        self._field(record, "flags", "i8", flags)
        self._field(record, "item", "i64", NO_ITEM if item is None else self.function.load(item.name))
        for position, word in enumerate(words):
            pointer = self.record.argument(self.function, record, position)
            self.function.emit(f"store i64 {word}, {pointer}")
        return flags

    def _link(self, record: str, flags: int, links: tuple[Link, ...], words: int) -> None:
        """Links the first live record of `links` as the cause of `record`. Nothing is linked when none is live."""
        done = self.function.label("link.done")
        for link in links:
            if link.flag is None:
                self._copy(record, link, flags, words)
                break
            linked, skipped = self.function.label("link.live"), self.function.label("link.skip")
            self.function.emit(f"br i1 {self.function.load(link.flag)}, label %{linked}, label %{skipped}")
            self.function.open(linked)
            self._copy(record, link, flags, words)
            self.function.emit(f"br label %{done}")
            self.function.open(skipped)
        self.function.emit(f"br label %{done}")
        self.function.open(done)

    def _copy(self, record: str, link: Link, flags: int, words: int) -> None:
        """Writes the class, site and words of the linked record after the record's own words, and HAS_CAUSE. The linked
        record's own cause is not kept, so CAUSE_TRUNCATED says so when it had one."""
        function, source = self.function, f"%{link.source}.slot"
        self._field(record, "cause_class", "i16", self._loaded(source, "class", "i16"))
        self._field(record, "cause_site", "i16", self._loaded(source, "site", "i16"))
        own = self._loaded(source, "flags", "i8")
        cause_bit = function.compute(f"and i8 {own}, {HAS_CAUSE}")
        nested = function.compute(f"icmp ne i8 {cause_bit}, 0")
        truncated = function.compute(f"select i1 {nested}, i8 {CAUSE_TRUNCATED}, i8 0")
        explicit = EXPLICIT_CAUSE | SUPPRESS_CONTEXT if link.explicit else 0
        value = function.compute(f"or i8 {truncated}, {flags | HAS_CAUSE | explicit}")
        function.emit(f"store i8 {value}, {self.record.field(function, record, 'flags')}")
        for position in range(self.record.slots - words):
            copied = function.compute(f"load i64, {self.record.argument(function, source, position)}")
            function.emit(f"store i64 {copied}, {self.record.argument(function, record, words + position)}")

    def _loaded(self, record: str, name: str, llvm_type: str) -> str:
        pointer = self.record.field(self.function, record, name)
        return self.function.compute(f"load {llvm_type}, {pointer}")

    def _field(self, record: str, name: str, llvm_type: str, operand: int | str) -> None:
        pointer = self.record.field(self.function, record, name)
        self.function.emit(f"store {llvm_type} {operand}, {pointer}")

    def _buffer_type(self) -> str:
        return self.function.dialect.pointer(BUFFER_SPACE)

    def _record_type(self) -> str:
        return self.function.dialect.stack_pointer(TYPE)

    def _word(self, tag: Tag, operand: str, dtype: Dtype, span: Span | None) -> str:
        """The 64-bit slot word of `operand` as the record codec holds it: a signed int sign-extended, a uint or bool
        zero-extended, a float its IEEE bits, a float16 widened to float32 first."""
        llvm_type = ScalarType.of(dtype, span)
        match tag:
            case Tag.INT:
                return self._widen("sext", llvm_type, operand)
            case Tag.UINT:
                return self._widen("zext", llvm_type, operand)
            case Tag.BOOL:
                return self.function.compute(f"zext i1 {operand} to i64")
            case Tag.FLOAT32:
                single = operand if dtype.bits == 32 else self.function.compute(f"fpext {llvm_type} {operand} to float")
                bits = self.function.compute(f"bitcast float {single} to i32")
                return self.function.compute(f"zext i32 {bits} to i64")
            case Tag.FLOAT64:
                return self.function.compute(f"bitcast double {operand} to i64")
        raise ValueError(f"a {tag} is not a scalar slot")

    def _widen(self, opcode: str, llvm_type: str, operand: str) -> str:
        if llvm_type == "i64":
            return operand
        return self.function.compute(f"{opcode} {llvm_type} {operand} to i64")
