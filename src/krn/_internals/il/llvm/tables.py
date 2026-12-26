from collections.abc import Sequence

from ....compiler.dtypes import U1, Dtype
from ....compiler.ir import TABLE_PREFIX
from ....errors import Span
from .family import Family
from .llvm_type import ScalarType
from .operand import Operand


class Tables(Family):
    """Prints the reads of constant tables, each named by its width and its bytes."""

    names = frozenset({"table"})

    def _index(self, width: int, operands: Sequence[Operand]) -> str:
        """The i64 index that codes of `width` bits make, the first operand's code the highest."""
        f, unit, index = self.function, "i16" if width > 8 else "i8", "0"
        for operand in operands:
            code = f.compute(f"and i64 {f.compute(f'zext {unit} {operand.text} to i64')}, {(1 << width) - 1}")
            index = f.compute(f"or i64 {f.compute(f'shl i64 {index}, {width}')}, {code}")
        return index

    def _word(self, pointer: str, space: int) -> str:
        """The i16 at a pointer to 2 bytes of a table in address space `space`, the first byte the low one."""
        f = self.function
        byte, word = (f.dialect.element_type(space, kind) for kind in ("i8", "i16"))
        return f.compute(f"load i16, {word} {f.compute(f'bitcast {byte} {pointer} to {word}')}, align 1")

    def value(self, name: str, dtype: Dtype, operands: Sequence[Operand], span: Span | None) -> str:
        """The entry of the table of `name` at the index that `operands`, its arguments' codes, make.

        It is a code where the result is a narrow float, an i1 where it is a test, and the i16 word of a table of 16-bit
        codes."""
        f = self.function
        width, _, spelled = name.removeprefix(TABLE_PREFIX).partition(".")
        data, wide = bytes.fromhex(spelled), int(width) > 8
        index = self._index(int(width), operands)
        array = f"[{len(data)} x i8]"
        space = f.dialect.constant_space
        base = f"{f.dialect.element_type(space, array)} {f.table(data, space)}"
        offset = f.compute(f"shl i64 {index}, 1") if wide else index
        pointer = f.compute(f"getelementptr inbounds {array}, {base}, i64 0, i64 {offset}")
        if wide:
            return self._word(pointer, space)
        byte = f.compute(f"load i8, {f.dialect.element_type(space, 'i8')} {pointer}, align 1")
        if dtype == U1:
            return f.compute(f"icmp ne i8 {byte}, 0")
        return byte if ScalarType.of(dtype, span) == "i8" else f.compute(f"zext i8 {byte} to i32")
