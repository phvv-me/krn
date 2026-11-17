"""Prints the `print` statement of a kernel: its literal text and values, separated by spaces, as Python prints them.

On NVIDIA it is a call to `vprintf` whose format ends in a newline. A value is written to an argument buffer that the
call reads, one field each in the order of the format's conversions. An integer prints as `%lld` or `%llu`, a float as
`%g`, and a bool as `True` or `False`, which `%s` prints from a pointer picked by a select. The device holds the lines
until the next sync, and the order of the lines of different lanes is not specified.

On Apple, Metal has no printf, so each lane's print is one `air.os_log` call. Its subsystem is `org.krn`, its category
the kernel's name, and its format a constant of `%ld`, `%lu` and `%g` with no newline, since the host ends each line.
The arguments are the fields of a struct, which the call reads as C varargs. A bool picks between two constant formats
with a select, since a format is a constant. Every call first adds one to the launch's line counter, kept or not, so the
host can report the lines the log buffer dropped.
"""

from abc import ABC, abstractmethod

from krn._internals.dataclass import value
from krn.compiler.dtypes import U1, Dtype, Kind
from krn.compiler.ir import Expr, Kernel, Print
from krn.compiler.validity import walk
from krn.errors import Span

from .dialect import CONSTANT_SPACE, DEVICE_SPACE, Dialect
from .function import Function
from .llvm_type import ScalarType
from .names import llvm_name
from .parameter import AirArgument, Parameter
from .scalars import Scalars

VPRINTF = "vprintf"
OS_LOG = "air.os_log"
SUBSYSTEM = "org.krn"
INFO = 1  # AIR's os_log level of info, which Metal reports as Info
LINES = "krn.lines"  # the launch's buffer whose first word counts every line its lanes emit, kept or not
Field = tuple[str, str]  # an argument: its LLVM type and the operand that holds it


@value
class Choice:
    """A bool a print shows as its text: `operand` is its i1, and the constant of each text is chosen by it."""

    operand: str


@value
class Printed:
    """A `print` ready to call in every lane: the constant of its NVVM format, or its pieces on AIR, where a bool is a
    `Choice` the call resolves, and the fields the call writes."""

    text: str
    pieces: tuple[str | Choice, ...]
    fields: tuple[Field, ...]


def prints(kernel: Kernel) -> bool:
    """Whether the kernel has a `print` statement anywhere in its body."""
    return any(isinstance(statement, Print) for statement in walk(kernel.body))


def lines_parameter(dialect: Dialect) -> Parameter:
    """The launch's line counter as a device buffer of uints, which an AIR kernel that prints takes after its slots and
    error buffer. Its first word counts every line the lanes emit."""
    air = AirArgument(type_name="uint", space=DEVICE_SPACE, access="air.read_write")
    return Parameter(type=dialect.pointer(DEVICE_SPACE), name=LINES, air=air)


def printing_for(function: Function, scalars: Scalars) -> Printing:
    """The printer of `function`'s dialect: `vprintf` on NVIDIA, `air.os_log` on Apple."""
    return OSLog(function, scalars) if function.dialect.typed else VPrintf(function, scalars)


class Printing(ABC):
    """Prints `print` statements into one function. The operands are computed by `prepare` in every lane, since they may
    hold a collective, and `call` writes them and prints, so the caller decides whether a lane prints at all."""

    UNSIGNED: str  # the conversion of an unsigned integer, which is widened to 64 bits
    SIGNED: str  # the conversion of a signed integer, which is widened to 64 bits

    def __init__(self, function: Function, scalars: Scalars) -> None:
        self.function = function
        self.scalars = scalars

    def prepare(self, stmt: Print) -> Printed:
        """The format of `stmt` and the arguments it prints."""
        pieces: list[str | Choice] = []
        fields: list[Field] = []
        for part in stmt.parts:
            if isinstance(part, str):
                pieces.append(part.replace("%", "%%"))
            else:
                piece, field = self._value(part)
                pieces.append(piece)
                if field is not None:
                    fields.append(field)
        return self._prepared(pieces, tuple(fields))

    @abstractmethod
    def call(self, printed: Printed) -> None:
        """Writes the arguments and prints the format with them."""

    @abstractmethod
    def _prepared(self, pieces: list[str | Choice], fields: tuple[Field, ...]) -> Printed:
        """The printed form of a statement's pieces and fields, which the dialect's format needs."""

    @abstractmethod
    def _bool(self, operand: str) -> tuple[str | Choice, Field | None]:
        """The piece and the argument of a bool, whose text the dialect prints."""

    @abstractmethod
    def _float(self, dtype: Dtype, operand: str, span: Span | None) -> Field:
        """The argument of a float of `dtype`, promoted to double as C's varargs promote it."""

    @abstractmethod
    def _double(self, operand: str) -> Field:
        """The argument of a double constant or value, which is passed as it is."""

    def _value(self, expr: Expr) -> tuple[str | Choice, Field | None]:
        """The conversion of one printed value and its argument, if it has one."""
        dtype, operand = expr.dtype, self.scalars.value(expr)
        match dtype.kind:
            case Kind.UINT if dtype == U1:
                return self._bool(operand)
            case Kind.FLOAT:
                return "%g", self._float(dtype, operand, expr.span)
            case Kind.PY_FLOAT:
                return "%g", self._double(operand)
            case Kind.UINT:
                return self.UNSIGNED, ("i64", self._widened("zext", dtype, operand, expr.span))
            case Kind.SINT:
                return self.SIGNED, ("i64", self._widened("sext", dtype, operand, expr.span))
            case Kind.PY_INT:
                return self.SIGNED, ("i64", operand)
        raise ValueError(f"a {dtype} is not a printable scalar")

    def _widened(self, opcode: str, dtype: Dtype, operand: str, span: Span | None) -> str:
        """An integer widened to i64 by `opcode`, or a float widened to double; a 64-bit value is its own widening."""
        if dtype.bits == 64:
            return operand
        target = "double" if dtype.kind is Kind.FLOAT else "i64"
        return self.function.compute(f"{opcode} {ScalarType.of(dtype, span)} {operand} to {target}")


class VPrintf(Printing):
    """The NVIDIA print: one `vprintf` of a module constant format, which ends in a newline."""

    UNSIGNED = "%llu"
    SIGNED = "%lld"

    def call(self, printed: Printed) -> None:
        if not printed.fields:
            self.function.invoke(VPRINTF, "i32", (("ptr", printed.text), ("ptr", "null")))
            return
        layout = "{ " + ", ".join(llvm_type for llvm_type, _ in printed.fields) + " }"
        buffer = self.function.generated("print")
        self.function.local(buffer, layout)
        base = f"ptr {self.function.slot(buffer)}"
        for position, (llvm_type, operand) in enumerate(printed.fields):
            pointer = self.function.compute(f"getelementptr inbounds {layout}, {base}, i32 0, i32 {position}")
            self.function.emit(f"store {llvm_type} {operand}, ptr {pointer}")
        self.function.invoke(VPRINTF, "i32", (("ptr", printed.text), ("ptr", self.function.slot(buffer))))

    def _prepared(self, pieces: list[str | Choice], fields: tuple[Field, ...]) -> Printed:
        text = self.function.constant(" ".join(str(piece) for piece in pieces) + "\n")
        return Printed(text=text, pieces=(), fields=fields)

    def _bool(self, operand: str) -> tuple[str | Choice, Field | None]:
        """A bool selects its text, which `%s` prints."""
        true, false = self.function.constant("True"), self.function.constant("False")
        return "%s", ("ptr", self.function.compute(f"select i1 {operand}, ptr {true}, ptr {false}"))

    def _float(self, dtype: Dtype, operand: str, span: Span | None) -> Field:
        return "double", self._widened("fpext", dtype, operand, span)

    def _double(self, operand: str) -> Field:
        return "double", operand


class OSLog(Printing):
    """The Apple print: one `air.os_log` call per lane, with the launch's line counter bumped before it."""

    UNSIGNED = "%lu"
    SIGNED = "%ld"

    def call(self, printed: Printed) -> None:
        function = self.function
        dialect = function.dialect
        counter = dialect.typed_pointer(function, DEVICE_SPACE, "i32", f"%{llvm_name(LINES)}")
        function.compute(f"atomicrmw add {counter}, i32 1 monotonic")
        subsystem = self._text(SUBSYSTEM)
        category = self._text(function.name)
        arguments, size = self._arguments(printed.fields)
        choices = [piece.operand for piece in printed.pieces if isinstance(piece, Choice)]
        function.invoke(
            OS_LOG,
            "void",
            (
                ("i8 addrspace(2)*", subsystem),
                ("i8 addrspace(2)*", category),
                ("i32", str(INFO)),
                ("i8 addrspace(2)*", self._format(printed.pieces, choices)),
                ("i8*", arguments),
                ("i64", str(size)),
            ),
        )

    def _prepared(self, pieces: list[str | Choice], fields: tuple[Field, ...]) -> Printed:
        return Printed(text="", pieces=tuple(pieces), fields=fields)

    def _bool(self, operand: str) -> tuple[str | Choice, Field | None]:
        """A bool is a choice of format, made in the call."""
        return Choice(operand=operand), None

    def _float(self, dtype: Dtype, operand: str, span: Span | None) -> Field:
        """A float promoted to double by its bits. Metal's compiler stops on a float-to-double conversion of a computed
        value (XPC_ERROR_CONNECTION_INTERRUPTED), since the GPU has no 64-bit float, so the double is built as integers:
        the sign, the exponent rebiased from 127 to 1023, and the fraction shifted into 52 bits. Subnormal floats are
        normalized by their leading bit, and the GPU's flush of subnormal arithmetic does not reach a load's bits."""
        single = (
            operand
            if dtype.bits == 32
            else self.function.compute(f"fpext {ScalarType.of(dtype, span)} {operand} to float")
        )
        return "i64", self._double_bits(single)

    def _double(self, operand: str) -> Field:
        return "i64", self.function.compute(f"bitcast double {operand} to i64")

    def _double_bits(self, single: str) -> str:
        """The i64 bits of the double that holds the float32 `single`, as integer instructions: a normal float rebiases
        its exponent and shifts its fraction into place, an infinity or NaN keeps its fraction, and a subnormal shifts
        its leading bit to the implicit position, with the exponent that its position gives."""
        f = self.function
        bits = f.compute(f"bitcast float {single} to i32")
        sign = f.compute(f"lshr i32 {bits}, 31")
        sign64 = f.compute(f"shl i64 {f.compute(f'zext i32 {sign} to i64')}, 63")
        biased = f.compute(f"lshr i32 {bits}, 23")
        biased = f.compute(f"and i32 {biased}, 255")
        mantissa = f.compute(f"and i32 {bits}, 8388607")
        mantissa64 = f.compute(f"zext i32 {mantissa} to i64")
        normal_fraction = f.compute(f"shl i64 {mantissa64}, 29")
        widened = f.compute(f"zext i32 {biased} to i64")
        normal_exponent = f.compute(f"add i64 {widened}, 896")
        leading = f.invoke("llvm.ctlz.i32", "i32", (("i32", mantissa), ("i1", "false")))
        position = f.compute(f"sub i32 31, {leading}")
        position64 = f.compute(f"zext i32 {position} to i64")
        subnormal_exponent = f.compute(f"add i64 {position64}, 874")
        shift = f.compute(f"sub i64 52, {position64}")
        shifted = f.compute(f"shl i64 {mantissa64}, {shift}")
        subnormal_fraction = f.compute(f"and i64 {shifted}, 4503599627370495")
        empty = f.compute(f"icmp eq i32 {mantissa}, 0")
        zero_exponent = f.compute(f"icmp eq i32 {biased}, 0")
        max_exponent = f.compute(f"icmp eq i32 {biased}, 255")
        sub_exponent = f.compute(f"select i1 {empty}, i64 0, i64 {subnormal_exponent}")
        sub_fraction = f.compute(f"select i1 {empty}, i64 0, i64 {subnormal_fraction}")
        exponent = f.compute(f"select i1 {max_exponent}, i64 2047, i64 {normal_exponent}")
        exponent = f.compute(f"select i1 {zero_exponent}, i64 {sub_exponent}, i64 {exponent}")
        fraction = f.compute(f"select i1 {zero_exponent}, i64 {sub_fraction}, i64 {normal_fraction}")
        exponent_bits = f.compute(f"shl i64 {exponent}, 52")
        high = f.compute(f"or i64 {sign64}, {exponent_bits}")
        return f.compute(f"or i64 {high}, {fraction}")

    def _format(self, pieces: tuple[str | Choice, ...], choices: list[str], taken: tuple[bool, ...] = ()) -> str:
        """The operand of the format: the constant of the text the pieces make when the bools are `taken`, which the
        call selects by one select per bool, in the order the bools were printed."""
        if len(taken) < len(choices):
            when_true = self._format(pieces, choices, (*taken, True))
            when_false = self._format(pieces, choices, (*taken, False))
            return self.function.compute(
                f"select i1 {choices[len(taken)]}, i8 addrspace(2)* {when_true}, i8 addrspace(2)* {when_false}"
            )
        words = iter(taken)
        text = " ".join(
            ("True" if next(words) else "False") if isinstance(piece, Choice) else piece for piece in pieces
        )
        return self._text(text)

    def _text(self, text: str) -> str:
        """The operand of a pointer to the NUL-ended constant of `text`, in the constant address space."""
        name = self.function.constant(text, CONSTANT_SPACE)
        size = len(text.encode()) + 1
        return self.function.compute(
            f"getelementptr inbounds [{size} x i8], [{size} x i8] addrspace(2)* {name}, i64 0, i64 0"
        )

    def _arguments(self, fields: tuple[Field, ...]) -> tuple[str, int]:
        """The operand of the packed arguments and their size in bytes: a struct of the fields in a stack slot, whose
        address is passed as an i8 pointer. Every field is an 8-byte word, so the struct has no padding and no tail."""
        if not fields:
            return "null", 0
        function = self.function
        layout = "{ " + ", ".join(llvm_type for llvm_type, _ in fields) + " }"
        slot = function.generated("log")
        function.local(slot, layout)
        base = f"{function.dialect.stack_pointer(layout)} {function.slot(slot)}"
        for position, (llvm_type, operand) in enumerate(fields):
            pointer = function.compute(f"getelementptr inbounds {layout}, {base}, i32 0, i32 {position}")
            function.emit(f"store {llvm_type} {operand}, {function.dialect.stack_pointer(llvm_type)} {pointer}")
        pointer = function.compute(f"bitcast {base} to i8*")
        return pointer, 8 * len(fields)
