"""Correctness folder F1: float16 and bfloat16 patterns in exact rational arithmetic, with no library.

A pattern decodes as a sign bit, an exponent field with bias 2^(e-1) - 1 and a mantissa field; the all-ones exponent is
infinity or NaN. bfloat16 rounds a float16 value to nearest even by keeping eight significant bits, with the subnormal
quantum 2^-133 below the normal range. The reference has one row per pattern and the columns are the float16 value, its
bfloat16 rounding and the bfloat16 value of the same pattern, all as float64.
"""

import math
from fractions import Fraction

import numpy as np

FLOAT16 = (5, 10, 15)  # exponent bits, mantissa bits, bias
BFLOAT16 = (8, 7, 127)
BFLOAT16_MIN_EXPONENT = -126  # the least normal exponent; below it the quantum is fixed at 2^-133


def decode(code: int, layout: tuple[int, int, int]) -> Fraction | float:
    """The value of one pattern in `layout`: a Fraction when finite, the float infinity or NaN otherwise."""
    exponent_bits, mantissa_bits, bias = layout
    sign = -1 if code >> (exponent_bits + mantissa_bits) else 1
    exponent = (code >> mantissa_bits) & ((1 << exponent_bits) - 1)
    mantissa = code & ((1 << mantissa_bits) - 1)
    if exponent == (1 << exponent_bits) - 1:
        return sign * float("inf") if mantissa == 0 else float("nan")
    if exponent == 0 and mantissa == 0:
        return math.copysign(0.0, sign)  # a Fraction has no -0, and the pattern of -0 must decode to it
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


def reference(codes: np.ndarray) -> np.ndarray:
    """Each pattern's float16 value, its bfloat16 rounding and its bfloat16 value: shape (codes, 3), float64."""
    rows = []
    for code in codes:
        value = decode(int(code), FLOAT16)
        rows.append((float(value), to_bfloat16(value), float(decode(int(code), BFLOAT16))))
    return np.array(rows, np.float64)
