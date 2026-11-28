"""Correctness folder N2 (directed arithmetic): float32 add and multiply rounded toward minus infinity, toward plus
infinity and toward zero, each result checked against the exact rational value, in Fraction arithmetic.

Each pair is two float32 values. The exact sum and the exact product are Fractions. A directed result is the float32
value on the named side of the exact one: the largest float32 at most it (rd), the smallest at least it (ru), and rd
for a positive value or ru for a negative one (rz). An exact result is its own rounding in every mode. The reference has
one row per pair and six columns, as float64: the sum rounded down, up and toward zero, then the product.
"""

import math
from fractions import Fraction

import numpy as np


def floor_f32(exact: Fraction) -> float:
    """The largest float32 value at most `exact`, as a float64 with no error."""
    value = np.float32(float(exact))
    while Fraction(float(value)) > exact:
        value = np.nextafter(value, np.float32(-np.inf))
    while True:
        above = np.nextafter(value, np.float32(np.inf))
        if Fraction(float(above)) > exact:
            return float(value)
        value = above


def ceil_f32(exact: Fraction) -> float:
    """The smallest float32 value at least `exact`, as a float64 with no error."""
    value = np.float32(float(exact))
    while Fraction(float(value)) < exact:
        value = np.nextafter(value, np.float32(np.inf))
    while True:
        below = np.nextafter(value, np.float32(-np.inf))
        if Fraction(float(below)) < exact:
            return float(value)
        value = below


def rounded(exact: Fraction, negative: tuple[bool, ...]) -> tuple[float, ...]:
    """The three directed roundings of one exact value: toward minus infinity, plus infinity, and zero. A zero result
    takes the sign `negative` names for its mode, which a Fraction cannot carry."""
    down, up = floor_f32(exact), ceil_f32(exact)
    results = (down, up, down if exact >= 0 else up)
    return tuple(
        math.copysign(0.0, -1.0 if sign else 1.0) if result == 0 else result
        for result, sign in zip(results, negative, strict=True)
    )


def reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The six directed results of every pair: shape (pairs, 6), float64.

    The signs of zero follow IEEE 754 (section 6.3): an exact zero sum is -0 rounded toward minus infinity when either
    term is negative, and in the other modes only when both terms are -0; a zero product, exact or underflowed,
    carries the product's sign."""
    rows = []
    for x, y in zip(a.tolist(), b.tolist(), strict=True):
        left, right = Fraction(x), Fraction(y)
        x_negative, y_negative = math.copysign(1, x) < 0, math.copysign(1, y) < 0
        if left + right == 0:
            sum_sign = (x_negative or y_negative, x_negative and y_negative, x_negative and y_negative)
        else:
            sum_sign = (left + right < 0,) * 3
        product_sign = (x_negative != y_negative,) * 3
        rows.append(rounded(left + right, sum_sign) + rounded(left * right, product_sign))
    return np.array(rows, np.float64)
