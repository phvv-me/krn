import math

from ...compiler.dtypes import BF16, U1, Dtype, Kind
from ...compiler.ir import Op as Arith
from ...compiler.operators import BINARY, COMPARISONS, WRAPPING
from .ops import CastKind
from .types import Type, is_integral
from .values import ConstValue

DIVISIONS = (Arith.DIV, Arith.MOD)
F32_DIGITS = 24
SHIFTS = (Arith.SHL, Arith.SHR)
WHOLE = {**BINARY, **WRAPPING}


def _as_type(dtype: Dtype, number: int) -> ConstValue:
    """A computed integer as the constant of `dtype`: a bool for `u1`."""
    return bool(number & 1) if dtype == U1 else dtype.wrapped(number)


class Arithmetic:
    """The value of an operation over constants, or None where Python does not compute it.

    That is a float result (rounding belongs to the device), a division by zero, and an overflow of a checked
    conversion."""

    @staticmethod
    def binary(op: Arith, lhs: ConstValue, rhs: ConstValue, operand: Type, result: Type) -> ConstValue | None:
        if op in COMPARISONS:
            named = isinstance(lhs, str), isinstance(rhs, str)
            known = not any(named) or (all(named) and op in (Arith.EQ, Arith.NE))
            return bool(COMPARISONS[op](lhs, rhs)) if known else None
        if op in (Arith.LAND, Arith.LOR):
            return bool(BINARY[op](lhs, rhs))
        if not (is_integral(result) and isinstance(lhs, int) and isinstance(rhs, int)):
            return None
        a, b = int(lhs), int(rhs)
        if op is Arith.MUL_OVERFLOWS:
            return isinstance(operand, Dtype) and a * b != operand.wrapped(a * b)
        if op not in WHOLE or (op in DIVISIONS and b == 0) or (op in SHIFTS and b < 0):
            return None
        if op in SHIFTS and result.kind is not Kind.PY_INT and b >= result.bits:
            return _as_type(result, -1 if op is Arith.SHR and a < 0 else 0)
        return _as_type(result, WHOLE[op](a, b))

    @staticmethod
    def cast(x: ConstValue, kind: CastKind, result: Type) -> ConstValue | None:
        """An integer in another integer type. A wrapping cast keeps the low bits, a conversion the value.

        A value that does not fit is not folded, since the device raises or saturates."""
        if kind is CastKind.BITCAST or not (is_integral(result) and isinstance(x, int) and result != U1):
            return None
        held = result.wrapped(int(x))
        return held if kind is CastKind.WRAP or held == int(x) else None

    @staticmethod
    def nearest(half: Dtype, value: float) -> float:
        """The value of a 16-bit float type nearest to a finite `value`, ties to even.

        Past the largest that is an infinity."""
        largest = 1 << half.bits - half.man - 2
        quantum = math.ldexp(1.0, max(math.frexp(value)[1] - half.man - 1, 2 - largest - half.man))
        rounded = round(value / quantum) * quantum
        return math.copysign(math.inf, value) if math.frexp(rounded)[1] > largest else rounded

    @staticmethod
    def reciprocal(half: Dtype, divisor: float) -> tuple[float, float] | None:
        """The f32 numbers `first` and `rest` for which `fma(x, first, x * rest)` is `x / divisor`.

        It is so for every `x` of a 16-bit float type; None where f32 has no such numbers. An f16 takes the reciprocal
        cut toward zero and what is left, so both have one sign and an infinite `x` stays infinite. A bf16 has too few
        digits for a quotient near a tie, so its `rest` is 0, and `first` is rounded away from zero: a quotient of
        2**-126 is not flushed."""
        mantissa, exponent = math.frexp(1.0 / divisor)
        if not -125 <= exponent <= 127:
            return None
        digits = mantissa * 2**F32_DIGITS
        whole = math.copysign(math.ceil(abs(digits)), digits) if half == BF16 else math.trunc(digits)
        first = math.ldexp(whole, exponent - F32_DIGITS)
        return first, 0.0 if half == BF16 else (1.0 - divisor * first) / divisor

    @staticmethod
    def unary(op: Arith, x: ConstValue, result: Type) -> ConstValue | None:
        if op is Arith.NOT:
            return not x
        if isinstance(x, float) and op is Arith.NEG:
            return -x
        if not (is_integral(result) and isinstance(x, int)):
            return None
        return _as_type(result, -int(x) if op is Arith.NEG else ~int(x))
