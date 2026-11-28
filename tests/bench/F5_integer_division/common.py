"""Correctness folder F5 (division): floor division and remainder of int8 pairs, in Python integers, with no library.

The high byte of a pattern is the dividend and the low byte the divisor, both read as int8. `//` and `%` keep Python's
floor semantics (math-semantics rule 1), so dividend = quotient * divisor + remainder, the remainder taking the
divisor's sign. Two pairs are refusals, not rows: a zero divisor (a checked error, rule 12), and the signed minimum over
-1, whose quotient does not fit and raises OverflowError (math-semantics rule 13). Both are integration cases. The
reference has one row per pattern and one column per result, quotient then remainder; a refused row is NaN.
"""

import numpy as np


def operands(code: int) -> tuple[int, int]:
    """The dividend (high byte) and divisor (low byte) of a pattern, as int8."""
    high, low = code >> 8, code & 0xFF
    return (high - 256 if high >= 128 else high), (low - 256 if low >= 128 else low)


def refused(dividend: int, divisor: int) -> bool:
    """Whether a pattern is a refusal: a zero divisor, or the signed minimum over -1."""
    return divisor == 0 or (dividend == -128 and divisor == -1)


def reference(codes: np.ndarray) -> np.ndarray:
    """The floor quotient and remainder of each pattern, shape (codes, 2), float64; NaN for a refused pattern."""
    rows = []
    for code in codes:
        dividend, divisor = operands(int(code))
        if refused(dividend, divisor):
            rows.append((float("nan"), float("nan")))
        else:
            rows.append((dividend // divisor, dividend % divisor))
    return np.array(rows, np.float64)
