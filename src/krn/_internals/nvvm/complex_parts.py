"""Prints complex values, each a vector of its two parts, the real part first, as numpy stores a complex element.

No target has a complex scalar, and every printed dialect has a vector of two floats, so a complex value is that
vector: a load, a store, a select, a sum, a difference and a negation are the vector's own instructions. A product and
a quotient are computed from the parts, in NumPy's order of operations, so the device gives NumPy's bits wherever its
float arithmetic is IEEE. Every other complex function is krn source over the parts (`krn.math`), so this file prints
arithmetic and the parts only.
"""

from ...compiler.dtypes import Dtype, complex_of, part_of
from ...compiler.ir import Fn, Op
from ...errors import Span, TargetError
from .function import Function
from .literal import Literal
from .llvm_type import TARGET, ScalarType

SUMS = {Op.ADD: "fadd", Op.SUB: "fsub"}
REAL, IMAGINARY = 0, 1


class ComplexParts:
    """The instructions of one function's complex values. `dtype` is always the complex type of the operation."""

    def __init__(self, function: Function) -> None:
        self.function = function

    def _float(self, opcode: str, part: str, lhs: str, rhs: str) -> str:
        return self.function.compute(f"{opcode} {part} {lhs}, {rhs}")

    def _magnitude(self, part: str, value: str, zero: str) -> str:
        """|value| for a comparison of sizes: the negation of a negative value, and a NaN as it is."""
        negative = self.function.compute(f"fcmp olt {part} {value}, {zero}")
        flipped = self.function.compute(f"fneg {part} {value}")
        return self.function.compute(f"select i1 {negative}, {part} {flipped}, {part} {value}")

    def _order(self, part: str, divisor: tuple[str, str], zero: str) -> tuple[str, str]:
        """Two flags of a divisor: whether its real part is the larger, and whether both parts are zero."""
        size_real, size_imaginary = (self._magnitude(part, value, zero) for value in divisor)
        real_zero = self.function.compute(f"fcmp oeq {part} {size_real}, {zero}")
        imaginary_zero = self.function.compute(f"fcmp oeq {part} {size_imaginary}, {zero}")
        real_larger = self.function.compute(f"fcmp oge {part} {size_real}, {size_imaginary}")
        return real_larger, self.function.compute(f"and i1 {real_zero}, {imaginary_zero}")

    def _product(self, dtype: Dtype, lhs: str, rhs: str, span: Span | None) -> str:
        """(a + bi)(c + di) is (ac - bd) + (ad + bc)i, each part rounded as its own three operations."""
        part = ScalarType.of(part_of(dtype), span)
        (a, b), (c, d) = self.parts(dtype, lhs, span), self.parts(dtype, rhs, span)
        real = self._float("fsub", part, self._float("fmul", part, a, c), self._float("fmul", part, b, d))
        imaginary = self._float("fadd", part, self._float("fmul", part, a, d), self._float("fmul", part, b, c))
        return self.joined(dtype, real, imaginary, span)

    def _quotient(self, dtype: Dtype, lhs: str, rhs: str, span: Span | None) -> str:
        """Smith's division, as NumPy divides.

        The divisor's larger part scales the other, so neither square is formed. A zero divisor divides each part of
        the dividend by positive zero, which gives an infinity or a NaN. Both orders are computed and one is selected,
        since no float instruction traps."""
        part_type = part_of(dtype)
        part, zero = ScalarType.of(part_type, span), Literal.of(0.0, part_type, span)
        dividend, (c, d) = self.parts(dtype, lhs, span), self.parts(dtype, rhs, span)
        by_real = self._scaled(part_type, dividend, c, d, real_larger=True)
        by_imaginary = self._scaled(part_type, dividend, d, c, real_larger=False)
        by_zero = tuple(self._float("fdiv", part, value, zero) for value in dividend)
        real_larger, no_divisor = self._order(part, (c, d), zero)
        chosen = [
            self._selected(part, real_larger, self._selected(part, no_divisor, zeroed, real_first), imaginary_first)
            for zeroed, real_first, imaginary_first in zip(by_zero, by_real, by_imaginary, strict=True)
        ]
        return self.joined(dtype, chosen[REAL], chosen[IMAGINARY], span)

    def _scaled(
        self, part_type: Dtype, dividend: tuple[str, str], larger: str, smaller: str, *, real_larger: bool
    ) -> tuple[str, str]:
        """The parts of Smith's quotient where `larger` is the divisor's larger part.

        `real_larger` says that part is the real one. The smaller part over the larger is the ratio that scales the
        dividend, and the divisor's size is the larger part plus the smaller times that ratio."""
        a, b = dividend
        part = ScalarType.of(part_type)
        ratio = self._float("fdiv", part, smaller, larger)
        size = self._float("fadd", part, larger, self._float("fmul", part, smaller, ratio))
        scale = self._float("fdiv", part, Literal.of(1.0, part_type, None), size)
        if real_larger:
            real = self._float("fadd", part, a, self._float("fmul", part, b, ratio))
            imaginary = self._float("fsub", part, b, self._float("fmul", part, a, ratio))
        else:
            real = self._float("fadd", part, self._float("fmul", part, a, ratio), b)
            imaginary = self._float("fsub", part, self._float("fmul", part, b, ratio), a)
        return self._float("fmul", part, real, scale), self._float("fmul", part, imaginary, scale)

    def _selected(self, part: str, flag: str, then: str, orelse: str) -> str:
        return self.function.compute(f"select i1 {flag}, {part} {then}, {part} {orelse}")

    def binary(self, op: Op, dtype: Dtype, lhs: str, rhs: str, span: Span | None) -> str:
        """`lhs op rhs` on two values of one complex type."""
        if op in SUMS:
            return self.function.compute(f"{SUMS[op]} {ScalarType.of(dtype, span)} {lhs}, {rhs}")
        if op is Op.MUL:
            return self._product(dtype, lhs, rhs, span)
        if op is Op.DIV:
            return self._quotient(dtype, lhs, rhs, span)
        raise TargetError(
            f"the operator {op} on {dtype} values",
            TARGET,
            "a complex value takes + - * / and unary minus, and is not ordered",
            "compare or combine the parts, z.real and z.imag",
            span=span,
        )

    def joined(self, dtype: Dtype, real: str, imaginary: str, span: Span | None) -> str:
        if dtype.shares_a_byte:  # the first code in the low 4 bits of the byte, the other above it
            low = self.function.compute(f"and i8 {real}, 15")
            return self.function.compute(f"or i8 {low}, {self.function.compute(f'shl i8 {imaginary}, 4')}")
        vector, part = ScalarType.of(dtype, span), ScalarType.of(part_of(dtype), span)
        half = self.function.compute(f"insertelement {vector} undef, {part} {real}, i32 {REAL}")
        return self.function.compute(f"insertelement {vector} {half}, {part} {imaginary}, i32 {IMAGINARY}")

    def math(self, fn: Fn, dtype: Dtype, operands: tuple[str, ...], span: Span | None) -> str:
        """A complex value from two parts, a part of one, or its conjugate.

        `dtype` is the type of the result: the complex type for a value built or conjugated, and the part type for a
        part."""
        match fn:
            case Fn.COMPLEX:
                real, imaginary = operands
                return self.joined(dtype, real, imaginary, span)
            case Fn.REAL:
                return self.part(complex_of(dtype), operands[0], REAL, span)
            case Fn.IMAG:
                return self.part(complex_of(dtype), operands[0], IMAGINARY, span)
            case Fn.CONJ:
                real, imaginary = self.parts(dtype, operands[0], span)
                flipped = self.function.compute(f"fneg {ScalarType.of(part_of(dtype), span)} {imaginary}")
                return self.joined(dtype, real, flipped, span)
        raise TargetError(
            f"the {fn.value} function on complex values",
            TARGET,
            "the printer lowers the parts, the conjugate and the arithmetic of a complex value",
            "call the function of krn.math, which computes it from the parts",
            span=span,
        )

    def negated(self, dtype: Dtype, value: str, span: Span | None) -> str:
        return self.function.compute(f"fneg {ScalarType.of(dtype, span)} {value}")

    def part(self, dtype: Dtype, value: str, index: int, span: Span | None) -> str:
        if dtype.shares_a_byte:
            return self.function.compute(f"and i8 {value}, 15" if index == REAL else f"lshr i8 {value}, 4")
        return self.function.compute(f"extractelement {ScalarType.of(dtype, span)} {value}, i32 {index}")

    def parts(self, dtype: Dtype, value: str, span: Span | None) -> tuple[str, str]:
        return self.part(dtype, value, REAL, span), self.part(dtype, value, IMAGINARY, span)
