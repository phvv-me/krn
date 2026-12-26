from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import ClassVar

from ....compiler.dtypes import U1, Kind
from ....errors import Span, TargetError
from ...dataclass import value
from ..llvm.dialect import CONSTANT_SPACE, DEVICE_SPACE, Dialect
from ..llvm.function import Function
from ..llvm.names import llvm_name
from ..llvm.operand import Operand
from ..llvm.parameter import AirArgument, Parameter

VPRINTF = "vprintf"
OS_LOG = "air.os_log"
SUBSYSTEM = "org.krn"
INFO = 1
LINES = "krn.lines"
BACKENDS = {"host": "CPU", "amdgpu": "HIP", "spirv": "Level Zero"}
type Field = tuple[str, str]


@value
class Choice:
    """A bool a print shows as its text: `operand` is its i1, and the constant of each text is chosen by it."""

    operand: str


@value
class Printed:
    """A `print` ready to call: the constant of its format where the dialect has one text, or its pieces where a bool
    is a `Choice` the call resolves, and the fields the call writes."""

    text: str
    pieces: tuple[str | Choice, ...]
    fields: tuple[Field, ...]


def lines_parameter(dialect: Dialect) -> Parameter | None:
    """The buffer whose first word counts the lines a launch's lanes print.

    It is bound after the error buffer, and only a dialect whose print is lossy has it (AIR's log state drops the lines
    past its size); the others have None."""
    if dialect.name not in Printing.DIALECTS or not Printing.DIALECTS[dialect.name].counted:
        return None
    return Parameter(type=dialect.pointer(DEVICE_SPACE), name=LINES, air=AirArgument.written("uint", DEVICE_SPACE))


class Printing(ABC):
    """Prints `print` operations into one function. `prepare` computes the format and the arguments, in every lane,
    and `call` writes them and prints, so the caller decides whether a lane prints at all."""

    DIALECTS: ClassVar[dict[str, type[Printing]]] = {}
    UNSIGNED: ClassVar[str]
    SIGNED: ClassVar[str]
    counted: ClassVar[bool] = False

    def __init_subclass__(cls, dialect: str) -> None:
        Printing.DIALECTS[dialect] = cls

    def __init__(self, function: Function) -> None:
        self.function = function

    @staticmethod
    def of(function: Function, span: Span | None) -> Printing:
        """The printer of `function`'s dialect: `vprintf` on NVIDIA and `air.os_log` on Apple. A dialect whose backend
        reads no printed line refuses the print by name."""
        dialect = function.dialect
        if (printing := Printing.DIALECTS.get(dialect.name)) is None:
            backend = BACKENDS.get(dialect.name, dialect.name)
            raise TargetError(
                "print in a kernel",
                dialect.target_name,
                f"the {backend} backend has no print sink yet",
                "remove the print, write the values to an output tensor, or run the kernel on an NVIDIA or Apple GPU",
                span=span,
            )
        return printing(function)

    def prepare(self, pieces: Sequence[str | None], operands: Sequence[Operand]) -> Printed:
        """The format of a print's `pieces` and the arguments it prints.

        pieces: the texts of the line in order, None where the next of `operands` goes.
        """
        values = iter(operands)
        spelled: list[str | Choice] = []
        fields: list[Field] = []
        for piece in pieces:
            if piece is not None:
                spelled.append(piece.replace("%", "%%"))
                continue
            conversion, field = self._value(next(values))
            spelled.append(conversion)
            if field is not None:
                fields.append(field)
        return self._prepared(spelled, tuple(fields))

    @abstractmethod
    def call(self, printed: Printed) -> None:
        """Writes the arguments and prints the format with them."""

    @abstractmethod
    def _prepared(self, pieces: list[str | Choice], fields: tuple[Field, ...]) -> Printed:
        """The printed form of a print's pieces and fields, which the dialect's format needs."""

    @abstractmethod
    def _bool(self, operand: str) -> tuple[str | Choice, Field | None]:
        """The piece and the argument of a bool, whose text the dialect prints."""

    @abstractmethod
    def _float(self, operand: Operand) -> Field:
        """The argument of a float32 or float64 operand, promoted to double as C's varargs promote it."""

    def _value(self, operand: Operand) -> tuple[str | Choice, Field | None]:
        """The conversion of one printed value and its argument, if it has one."""
        dtype = operand.dtype
        match dtype.kind:
            case Kind.UINT if dtype == U1:
                return self._bool(operand.text)
            case Kind.FLOAT | Kind.PY_FLOAT:
                return "%g", self._float(operand)
            case Kind.UINT:
                return self.UNSIGNED, ("i64", self.function.widened("zext", *operand.pair))
            case Kind.SINT | Kind.PY_INT:
                return self.SIGNED, ("i64", self.function.widened("sext", *operand.pair))
        raise ValueError(f"a {dtype} is not a printable scalar")


class VPrintf(Printing, dialect="nvvm"):
    """The NVIDIA print: one `vprintf` of a module constant format, which ends in a newline."""

    UNSIGNED = "%llu"
    SIGNED = "%lld"

    def _bool(self, operand: str) -> tuple[str | Choice, Field | None]:
        """A bool selects its text, which `%s` prints."""
        true, false = self.function.constant("True"), self.function.constant("False")
        return "%s", ("ptr", self.function.compute(f"select i1 {operand}, ptr {true}, ptr {false}"))

    def _float(self, operand: Operand) -> Field:
        if operand.type == "double":
            return "double", operand.text
        return "double", self.function.compute(f"fpext {operand.type} {operand.text} to double")

    def _prepared(self, pieces: list[str | Choice], fields: tuple[Field, ...]) -> Printed:
        text = self.function.constant(" ".join(str(piece) for piece in pieces) + "\n")
        return Printed(text=text, pieces=(), fields=fields)

    def call(self, printed: Printed) -> None:
        function = self.function
        if not printed.fields:
            function.invoke(VPRINTF, "i32", (("ptr", printed.text), ("ptr", "null")))
            return
        layout = "{ " + ", ".join(llvm_type for llvm_type, _ in printed.fields) + " }"
        buffer = function.generated("print")
        function.local(buffer, layout)
        base = f"ptr {function.slot(buffer)}"
        for position, (llvm_type, operand) in enumerate(printed.fields):
            pointer = function.compute(f"getelementptr inbounds {layout}, {base}, i32 0, i32 {position}")
            function.emit(f"store {llvm_type} {operand}, ptr {pointer}")
        function.invoke(VPRINTF, "i32", (("ptr", printed.text), ("ptr", function.slot(buffer))))


class OSLog(Printing, dialect="air"):
    """The Apple print: one `air.os_log` call per lane, with the launch's line counter bumped before it."""

    UNSIGNED = "%lu"
    SIGNED = "%ld"
    counted = True

    def _arguments(self, fields: tuple[Field, ...]) -> tuple[str, int]:
        """The operand of the packed arguments and their size in bytes.

        They are a struct of the fields in a stack slot, whose address is passed as an i8 pointer. Every field is an
        8-byte word, so the struct has no padding and no tail."""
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

    def _bool(self, operand: str) -> tuple[str | Choice, Field | None]:
        """A bool is a choice of format, made in the call."""
        return Choice(operand=operand), None

    def _double_bits(self, single: str) -> str:
        """The i64 bits of the double that holds the float32 `single`, as integer instructions.

        A normal float rebiases its exponent and shifts its fraction into place, an infinity or NaN keeps its fraction,
        and a subnormal shifts its leading bit to the implicit position, with the exponent that its position gives."""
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

    def _float(self, operand: Operand) -> Field:
        """A float promoted to double by its bits, since the device has no double to extend it to."""
        if operand.type == "double":
            return "i64", self.function.compute(f"bitcast double {operand.text} to i64")
        return "i64", self._double_bits(operand.text)

    def _format(self, pieces: tuple[str | Choice, ...], choices: list[str], taken: tuple[bool, ...] = ()) -> str:
        """The operand of the format: the constant of the text the pieces make when the bools are `taken`.

        The call selects it by one select per bool, in the order the bools were printed."""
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

    def _prepared(self, pieces: list[str | Choice], fields: tuple[Field, ...]) -> Printed:
        return Printed(text="", pieces=tuple(pieces), fields=fields)

    def _text(self, text: str) -> str:
        """The operand of a pointer to the NUL-ended constant of `text`, in the constant address space."""
        name = self.function.constant(text, CONSTANT_SPACE)
        size = len(text.encode()) + 1
        return self.function.compute(
            f"getelementptr inbounds [{size} x i8], [{size} x i8] addrspace(2)* {name}, i64 0, i64 0"
        )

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
