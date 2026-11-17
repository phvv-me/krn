"""Correctness folder F2: each float16 pattern decoded in closed form, with no library.

A float16 pattern is a sign bit, five exponent bits with bias 15 and ten mantissa bits. A nonzero exponent field gives
(1 + mantissa / 1024) * 2^(exponent - 15); a zero field gives the subnormals mantissa / 1024 * 2^-14. The all-ones
exponent is infinity when the mantissa is zero and NaN otherwise. The reference is the decoded value, its absolute value
and its negation, one row per pattern, float64, NaN where the pattern is NaN.
"""

import numpy as np

MANTISSA_BITS = 10
EXPONENT_BITS = 5
BIAS = 15


def decode(code: int) -> float:
    """The value of one float16 pattern, exact in float64."""
    sign = -1.0 if code >> 15 else 1.0
    exponent = (code >> MANTISSA_BITS) & ((1 << EXPONENT_BITS) - 1)
    mantissa = code & ((1 << MANTISSA_BITS) - 1)
    if exponent == (1 << EXPONENT_BITS) - 1:
        return sign * float("inf") if mantissa == 0 else float("nan")
    if exponent == 0:
        return sign * (mantissa / (1 << MANTISSA_BITS)) * 2.0 ** (1 - BIAS)
    return sign * (1 + mantissa / (1 << MANTISSA_BITS)) * 2.0 ** (exponent - BIAS)


def reference(codes: np.ndarray) -> np.ndarray:
    """Each pattern's value, absolute value and negation: shape (codes, 3), float64, NaN where the pattern is NaN."""
    rows = []
    for code in codes:
        value = decode(int(code))
        rows.append((value, abs(value), -value))
    return np.array(rows, np.float64)
