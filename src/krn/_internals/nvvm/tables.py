from ...compiler.dtypes import U1
from ...compiler.ir import TABLE_PREFIX, Intrinsic
from .function import Function
from .llvm_type import ScalarType


class Tables:
    """Prints a read of a constant table into one function and returns the name of its value."""

    def __init__(self, function: Function) -> None:
        self.function = function

    def value(self, expr: Intrinsic, operands: tuple[str, ...]) -> str:
        """The entry of the table of `expr` at the index of `operands`, the codes of its arguments: a code where the
        result is a narrow float, an i1 where it is a test, and the i16 word of a table of 16-bit codes."""
        f = self.function
        width, _, spelled = expr.name.removeprefix(TABLE_PREFIX).partition(".")
        data = bytes.fromhex(spelled)
        wide = int(width) > 8
        unit = "i16" if wide else "i8"
        index = "0"
        for operand in operands:
            code = f.compute(f"and i64 {f.compute(f'zext {unit} {operand} to i64')}, {(1 << int(width)) - 1}")
            index = f.compute(f"or i64 {f.compute(f'shl i64 {index}, {width}')}, {code}")
        array = f"[{len(data)} x i8]"
        space = f.dialect.constant_space
        name = f.table(data, space)
        base = f"{f.dialect.element_type(space, array)} {name}"
        offset = f.compute(f"shl i64 {index}, 1") if wide else index
        pointer = f.compute(f"getelementptr inbounds {array}, {base}, i64 0, i64 {offset}")
        if wide:
            return self._word(pointer, space)
        byte = f.compute(f"load i8, {f.dialect.element_type(space, 'i8')} {pointer}, align 1")
        if expr.dtype == U1:
            return f.compute(f"icmp ne i8 {byte}, 0")
        return byte if ScalarType.of(expr.dtype, expr.span) == "i8" else f.compute(f"zext i8 {byte} to i32")

    def _word(self, pointer: str, space: int) -> str:
        """The i16 at a pointer to 2 bytes of a table in address space `space`, the first byte the low one."""
        f = self.function
        byte, word = (f.dialect.element_type(space, kind) for kind in ("i8", "i16"))
        return f.compute(f"load i16, {word} {f.compute(f'bitcast {byte} {pointer} to {word}')}, align 1")
