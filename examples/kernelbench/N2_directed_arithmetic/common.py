"""Correctness folder N2 (directed arithmetic): float32 add and multiply rounded toward minus infinity, toward plus
infinity and toward zero, each result checked against the exact rational value, in Fraction arithmetic.

Each pair is two float32 values. The exact sum and the exact product are Fractions. A directed result is the float32
value on the named side of the exact one: the largest float32 at most it (rd), the smallest at least it (ru), and rd
for a positive value or ru for a negative one (rz). An exact result is its own rounding in every mode. The reference has
one row per pair and six columns, as float64: the sum rounded down, up and toward zero, then the product.
"""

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


def rounded(exact: Fraction) -> tuple[float, float, float]:
    """The three directed roundings of one exact value: toward minus infinity, plus infinity, and zero."""
    down, up = floor_f32(exact), ceil_f32(exact)
    return down, up, down if exact >= 0 else up


def reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The six directed results of every pair: shape (pairs, 6), float64."""
    rows = []
    for x, y in zip(a.tolist(), b.tolist(), strict=True):
        left, right = Fraction(x), Fraction(y)
        rows.append(rounded(left + right) + rounded(left * right))
    return np.array(rows, np.float64)
