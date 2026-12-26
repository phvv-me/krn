"""Conversions of every 16-bit pattern in exact arithmetic, with no library.

`floats`: a pattern decodes as a sign bit, an exponent field with bias 2^(e-1) - 1 and a mantissa field; the all-ones
exponent is infinity or NaN. bfloat16 rounds a float16 value to nearest even by keeping eight significant bits, with the
subnormal quantum 2^-133 below the normal range. The columns are the float16 value, its bfloat16 rounding and the
bfloat16 value of the same pattern.

`integers`: the narrowing keeps the low eight bits of the unsigned pattern, read as int8. The rounding reads the pattern
as int16 and rounds its value to float16's eleven significant bits, ties to even: a value of magnitude below 2^11 is
exact, and above it the quantum is 2^(e - 10), with e the binade of the value. The columns are the two results."""

import math
from fractions import Fraction

import numpy as np

FLOAT16 = (5, 10, 15)
BFLOAT16 = (8, 7, 127)
BFLOAT16_MIN_EXPONENT = -126


def decode(code: int, layout: tuple[int, int, int]) -> Fraction | float:
    """The value of one pattern in `layout`: a Fraction when finite, the float infinity or NaN otherwise."""
    exponent_bits, mantissa_bits, bias = layout
    sign = -1 if code >> (exponent_bits + mantissa_bits) else 1
    exponent = (code >> mantissa_bits) & ((1 << exponent_bits) - 1)
    mantissa = code & ((1 << mantissa_bits) - 1)
    if exponent == (1 << exponent_bits) - 1:
        return sign * float("inf") if mantissa == 0 else float("nan")
    if exponent == 0 and mantissa == 0:
        return math.copysign(0.0, sign)
    if exponent == 0:
        return sign * Fraction(mantissa, 1 << mantissa_bits) * Fraction(2) ** (1 - bias)
    return sign * Fraction((1 << mantissa_bits) + mantissa, 1 << mantissa_bits) * Fraction(2) ** (exponent - bias)


def binade(magnitude: Fraction | int) -> int:
    """The exponent e with 2^e <= magnitude < 2^(e+1), for a positive Fraction."""
    e = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    while Fraction(2) ** e > magnitude:
        e -= 1
    while Fraction(2) ** (e + 1) <= magnitude:
        e += 1
    return e


def to_bfloat16(value: Fraction | float) -> float:
    """The bfloat16 value nearest to `value`, ties to even, as float64; NaN and infinities pass through."""
    if isinstance(value, float):
        return value
    if value == 0:
        return 0.0
    magnitude = abs(value)
    quantum = Fraction(2) ** (max(binade(magnitude), BFLOAT16_MIN_EXPONENT) - BFLOAT16[1])
    rounded = round(magnitude / quantum) * quantum
    return float(rounded if value > 0 else -rounded)


def narrow(code: int) -> int:
    """The low eight bits of the pattern as int8."""
    low = code & 0xFF
    return low - 256 if low >= 128 else low


def signed16(code: int) -> int:
    """The pattern read as int16."""
    return code - 65536 if code >= 32768 else code


def round_to_float16(value: int) -> float:
    """The float16 nearest to an integer of int16 range, ties to even. Every such value is below float16's maximum."""
    magnitude = abs(value)
    if magnitude < 2048:
        return float(value)
    exponent = magnitude.bit_length() - 1
    quantum = 1 << (exponent - 10)
    quotient, remainder = divmod(magnitude, quantum)
    if 2 * remainder > quantum or (2 * remainder == quantum and quotient % 2 == 1):
        quotient += 1
    rounded = float(quotient * quantum)
    return rounded if value >= 0 else -rounded


def reference(codes: np.ndarray, kind: str) -> np.ndarray:
    """A row a pattern and a column a conversion, float64."""
    if kind == "integers":
        return np.array([(narrow(int(code)), round_to_float16(signed16(int(code)))) for code in codes], np.float64)
    rows = []
    for code in codes:
        value = decode(int(code), FLOAT16)
        rows.append((float(value), to_bfloat16(value), float(decode(int(code), BFLOAT16))))
    return np.array(rows, np.float64)
