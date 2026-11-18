"""Constant tables: the byte an index of codes reads from a table fixed when the kernel was captured.

A function of a float of 8 bits or fewer is the table of its result for every code (`krn.compiler.tabled`). The IR
carries a table as an intrinsic whose name holds its bytes, `table.<bits of a code>.<hex>`, so the text of a kernel is
still all that keys it. Here the bytes become a private constant array of the module, in the target's constant address
space, and a call reads the byte at the index its operands' codes form: the first operand in the high bits.
"""

from krn.compiler.dtypes import U1
from krn.compiler.ir import TABLE_PREFIX, Intrinsic

from .function import Function
from .llvm_type import ScalarType


class Tables:
    """Prints a read of a constant table into one function and returns the name of its value."""

    def __init__(self, function: Function) -> None:
        self.function = function

    def value(self, expr: Intrinsic, operands: tuple[str, ...]) -> str:
        """The byte of the table of `expr` at the index of `operands`, the i8 codes of its arguments: a code where the
        result is a narrow float, and an i1 where it is a test."""
        f = self.function
        width, _, spelled = expr.name.removeprefix(TABLE_PREFIX).partition(".")
        data = bytes.fromhex(spelled)
        index = "0"
        for operand in operands:
            code = f.compute(f"and i64 {f.compute(f'zext i8 {operand} to i64')}, {(1 << int(width)) - 1}")
            index = f.compute(f"or i64 {f.compute(f'shl i64 {index}, {width}')}, {code}")
        array = f"[{len(data)} x i8]"
        space = f.dialect.constant_space
        name = f.table(data, space)
        base = f"{f.dialect.element_type(space, array)} {name}"
        pointer = f.compute(f"getelementptr inbounds {array}, {base}, i64 0, i64 {index}")
        byte = f.compute(f"load i8, {f.dialect.element_type(space, 'i8')} {pointer}, align 1")
        if expr.dtype == U1:
            return f.compute(f"icmp ne i8 {byte}, 0")
        return byte if ScalarType.of(expr.dtype, expr.span) == "i8" else f.compute(f"zext i8 {byte} to i32")
