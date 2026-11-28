"""Correctness folder N2: the five rounding functions of each float16 value, in exact rational arithmetic, no library.

Each finite pattern is a Fraction. floor and ceil round toward minus and plus infinity, trunc toward zero, round to the
nearest integer with ties to even (Python's round on a Fraction), and round_away to the nearest with ties away from
zero. NaN and the infinities pass through unchanged. The reference has one row per pattern and one column per
function, in that order, as float64.
"""

import math
from fractions import Fraction

import numpy as np

MANTISSA_BITS = 10
EXPONENT_BITS = 5
BIAS = 15


def exact(code: int) -> Fraction | float:
    """The value of one float16 pattern as a Fraction, or as the float NaN or infinity it is."""
    sign = -1 if code >> 15 else 1
    exponent = (code >> MANTISSA_BITS) & ((1 << EXPONENT_BITS) - 1)
    mantissa = code & ((1 << MANTISSA_BITS) - 1)
    if exponent == (1 << EXPONENT_BITS) - 1:
        return sign * float("inf") if mantissa == 0 else float("nan")
    if exponent == 0:
        return sign * Fraction(mantissa, 1 << MANTISSA_BITS) * Fraction(2) ** (1 - BIAS)
    return sign * Fraction((1 << MANTISSA_BITS) + mantissa, 1 << MANTISSA_BITS) * Fraction(2) ** (exponent - BIAS)


def round_away(value: Fraction | int) -> int:
    """The nearest integer to `value`, with ties away from zero."""
    magnitude = math.floor(abs(value) + Fraction(1, 2))
    return magnitude if value >= 0 else -magnitude


def rounded(value: Fraction | float, negative: bool) -> tuple[float, ...]:
    """The five rounding functions of one value, NaN and infinities passed through. A zero result keeps the sign of
    the pattern, `negative`, as IEEE 754 rounds (ceil(-0.5) and floor(-0.0) are -0.0); a Fraction has no -0."""
    if isinstance(value, float):
        return (value,) * 5
    results = (math.floor(value), math.ceil(value), math.trunc(value), round(value), round_away(value))
    return tuple(math.copysign(float(result), -1.0 if negative else 1.0) for result in results)


def reference(codes: np.ndarray) -> np.ndarray:
    """The five roundings of every pattern: shape (codes, 5), float64."""
    return np.array([rounded(exact(int(code)), bool(int(code) >> 15)) for code in codes], np.float64)
