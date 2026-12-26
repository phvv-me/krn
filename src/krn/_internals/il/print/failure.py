from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from functools import partial

from ....compiler.ir import Chain, Raise
from ....compiler.ir import Kernel as IrKernel
from ....compiler.validity import walk
from ....exceptions.program import ProgramErrors
from ....exceptions.sites import RaiseSite
from ...records import Tag
from ...records.envelope import HAS_CLASS, SUPPRESS_CONTEXT
from ..llvm.coordinates import Coordinates
from ..llvm.dialect import Dialect
from ..llvm.function import Function
from ..llvm.operand import Operand
from ..llvm.parameter import AirArgument, Parameter
from ..llvm.record import REPORT, TYPE, ErrorRecord
from ..ops import Const, For, Op, While
from ..ops import Raise as IlRaise
from ..regions import Kernel
from ..regions import walk as walk_ops
from ..types import Level
from ..values import ConstValue, Value

ANY = "krn.masked.any"
BUFFER = "krn.err"
BUFFER_SPACE = 1
FLAG = "krn.failed"
MASKED = "krn.masked"
NO_ITEM = -1
RECORD = "krn.record"
RETURN = "return"
SLOT = f"%{RECORD}.slot"


def buffer_parameter(dialect: Dialect) -> Parameter:
    """The launch's error buffer as the kernel's last parameter: a global pointer on NVVM, a device buffer of bytes on
    AIR, whose metadata names it so Metal binds it."""
    air = AirArgument.written("uchar", BUFFER_SPACE) if dialect.typed else None
    return Parameter(type=dialect.pointer(BUFFER_SPACE), name=BUFFER, air=air)


class Failure:
    """The failure state of one kernel: whether a lane has failed, the record of its first failure, and a failed bit
    for each element of the loops that fail their elements one by one.

    `possible` says whether a raise can have failed the lane by the point being printed: what comes before the first
    raise is printed with no guard."""

    def __init__(self, function: Function, origin: IrKernel, errors: ProgramErrors, trips: Sequence[int]) -> None:
        """`trips` are the trip counts of the loops that hold a raise failing one element.

        Each gets its array of failed bits here (`element_trips`), before any loop is printed, so that a statement over
        the same elements that comes first in the kernel still reads the bits of a raise that follows."""
        self.function = function
        self.record, self.sites = ErrorRecord(errors.slots, function.dialect), errors.sites
        self.chains = {stmt.site.id: stmt.chain for stmt in walk(origin.body) if isinstance(stmt, Raise)}
        self.frames = {count: f"krn.masked.{number}" for number, count in enumerate(sorted(set(trips)))}
        self.possible = False
        self._scopes = 0
        function.local(RECORD, TYPE)
        function.struct_bytes[TYPE] = self.record.size
        for flag in (FLAG, MASKED, ANY):
            function.local(flag, "i1")
            function.store(flag, "false")
        for count, bits in self.frames.items():
            function.array(bits, "i1", count)
            function.counted(count, partial(self._set, bits, flag="false"))

    def _element(self, site: RaiseSite, operands: Sequence[Operand], item: str | None) -> None:
        """Reports one failing element of a masked raise and marks the lane failed from its point.

        Inside `in_element` that is the element's bit, and outside it the lane's whole flag."""
        with self._unfailed("element"):
            self._write(site, operands, item)
            self._report()
            self.function.store(MASKED, "true")
            self.function.store(ANY, "true")

    def _field(self, name: str, llvm_type: str, operand: int | str) -> None:
        self.function.emit(f"store {llvm_type} {operand}, {self.record.field(self.function, SLOT, name)}")

    def _first(self, site: RaiseSite, operands: Sequence[Operand], item: str | None) -> None:
        """Builds the record of `site` and sets the flag, unless the lane has failed already."""
        with self._unfailed("record"):
            self._write(site, operands, item)
            self.function.store(FLAG, "true")

    def _report(self) -> None:
        """Copies the lane's record into the launch's error buffer, with its block and thread ranks."""
        f, coordinates = self.function, Coordinates(self.function)
        block, thread = coordinates.block_rank(), coordinates.thread_rank()
        copied = f"{f.dialect.pointer(BUFFER_SPACE)} %{BUFFER}, {f.dialect.stack_pointer(TYPE)} {SLOT}"
        f.emit(f"call void @{REPORT}({copied}, i32 {block}, i32 {thread})")

    def _set(self, bits: str, register: str, flag: str) -> None:
        """Stores the i1 `flag` as the failed bit of the element that `register` holds in the array `bits`."""
        self.function.emit(f"store i1 {flag}, {self.function.element(bits, 'i1', register)}, align 1")

    @contextmanager
    def _unfailed(self, name: str) -> Generator[None]:
        """Skips what is printed inside in a lane that has failed already."""
        function = self.function
        writing, done = function.label(f"{name}.write"), function.label(f"{name}.done")
        function.emit(f"br i1 {self.failed()}, label %{done}, label %{writing}")
        function.open(writing)
        yield
        function.emit(f"br label %{done}")
        function.open(done)

    def _word(self, tag: Tag, operand: Operand) -> str:
        """The 64-bit slot word of `operand` as the record codec holds it.

        A signed int is sign-extended, a uint or bool zero-extended, a float its IEEE bits, and a float16 is widened to
        float32 first."""
        f, text = self.function, operand.text
        match tag:
            case Tag.INT:
                return self.function.widened("sext", *operand.pair)
            case Tag.UINT | Tag.BOOL:
                return self.function.widened("zext", *operand.pair)
            case Tag.FLOAT32:
                single = text if operand.dtype.bits == 32 else f.compute(f"fpext {operand.type} {text} to float")
                return f.compute(f"zext i32 {f.compute(f'bitcast float {single} to i32')} to i64")
            case Tag.FLOAT64:
                return f.compute(f"bitcast double {text} to i64")
        raise ValueError(f"a {tag} is not a scalar slot")

    def _write(self, site: RaiseSite, operands: Sequence[Operand], item: str | None) -> None:
        """Writes the record of `site` into the lane's record slot."""
        f = self.function
        words = [self._word(tag, operand) for tag, operand in zip(site.kinds, operands, strict=True)]
        chain = self.chains.get(site.id, Chain.CONTEXT)
        f.emit(f"store {TYPE} zeroinitializer, {f.dialect.stack_pointer(TYPE)} {SLOT}")
        self._field("class", "i16", site.class_id)
        self._field("site", "i16", site.id)
        self._field("flags", "i8", HAS_CLASS | (SUPPRESS_CONTEXT if chain is Chain.NONE else 0))
        self._field("item", "i64", NO_ITEM if item is None else item)
        for position, word in enumerate(words):
            f.emit(f"store i64 {word}, {self.record.argument(f, SLOT, position)}")

    def enter(self, loop: For | While) -> None:
        """Notes a loop that holds a raise: any trip after its first starts in a lane that may have failed."""
        self.possible = self.possible or any(
            isinstance(op, IlRaise) for region in loop.regions() for op in walk_ops(region)
        )

    def fail(
        self, site_id: int, operands: Sequence[Operand], item: str | None, *, deferred: bool, element: bool = False
    ) -> None:
        """Records the failure at `site_id` with the values `operands` (and the `item` of an `items` loop, when the
        raise names one).

        A lane that has failed already holds the raise back: it records nothing and takes no exit, so the barriers it
        reaches stay those of the other lanes."""
        f, site = self.function, self.sites[site_id]
        if element:
            self._element(site, operands, item)
            self.possible = True
            return
        running, held = f.label("raise.record"), f.label("raise.held")
        if not deferred:
            f.emit(f"br i1 {self.failed()}, label %{held}, label %{running}")
            f.open(running)
        self._first(site, operands, item)
        self.possible = True
        if not deferred:
            f.emit(f"br label %{RETURN}")
            f.open(held)

    def failed(self) -> str:
        """Whether the lane has failed, by a scalar record of its own or by an element of a masked raise: from then on
        its stores, atomics, loads and raises are held back, for the element that failed when the lane works on one, and
        for the lane otherwise."""
        if not self.possible:
            return "false"
        return self.function.compute(f"or i1 {self.function.load(FLAG)}, {self.function.load(MASKED)}")

    def finish(self) -> None:
        """Ends the kernel: the open block and every exit reach the return block, which reports a failed lane's scalar
        record once."""
        f = self.function
        f.emit(f"br label %{RETURN}")
        f.open(RETURN)
        reporting, done = f.label("report"), f.label("done")
        f.emit(f"br i1 {f.load(FLAG)}, label %{reporting}, label %{done}")
        f.open(reporting)
        self._report()
        f.emit(f"br label %{done}")
        f.open(done)

    def in_element(self, bits: str, register: str, body: Callable[[], None]) -> None:
        """Runs `body` for the element that `register` holds, failed or held back as that element alone.

        The lane's flag takes the element's bit of the array `bits` while `body` runs, and gives it the flag's value
        after."""
        if not self.possible:
            body()
            return
        f, outer = self.function, self.function.load(MASKED)
        f.store(MASKED, f.compute(f"load i1, {f.element(bits, 'i1', register)}, align 1"))
        self._scopes += 1
        body()
        self._scopes -= 1
        self._set(bits, register, f.load(MASKED))
        f.store(MASKED, outer if self._scopes else f.load(ANY))

    def skip_if_failed(self, write: Callable[[], None]) -> None:
        """Runs `write` only in a lane that has not failed: a store, which a failed lane suppresses."""
        if not self.possible:
            write()
            return
        f = self.function
        running, skipped = f.label("unfailed"), f.label("suppressed")
        f.emit(f"br i1 {self.failed()}, label %{skipped}, label %{running}")
        f.open(running)
        write()
        f.emit(f"br label %{skipped}")
        f.open(skipped)

    def value_unless_failed(self, llvm_type: str, zero: str, compute: Callable[[], str]) -> str:
        """The value `compute` gives in a lane that has not failed; a failed lane does not run it and takes `zero`."""
        if not self.possible:
            return compute()
        f = self.function
        running, skipped, joined = (f.label(name) for name in ("unfailed", "suppressed", "joined"))
        f.emit(f"br i1 {self.failed()}, label %{skipped}, label %{running}")
        f.open(running)
        value, ran = compute(), f.here()
        for label in (skipped, joined):
            f.emit(f"br label %{joined}")
            f.open(label)
        return f.compute(f"phi {llvm_type} [ {value}, %{ran} ], [ {zero}, %{skipped} ]")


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
    """The trip counts of the loops over a thread's elements that hold a raise failing one element, for which the
    failure declares an array of bits before the body is printed."""
    constants = {op.results[0]: op.value for op in walk_ops(kernel.body) if isinstance(op, Const)}
    return [
        count
        for loop in walk_ops(kernel.body)
        if isinstance(loop, For)
        and loop.level is Level.ELEMENTS
        and (count := trip_count(loop, constants))
        and any(is_element_raise(op) for op in walk_ops(loop.body))
    ]
