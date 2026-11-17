"""Correctness folder F5: wrapping int8 arithmetic in Python integers, with no library.

A pattern's high byte is the first int8 operand and its low byte the second. Each result is the exact Python sum,
difference or product, reduced into int8 by two's complement: wrap(v) = ((v + 128) mod 256) - 128. The reference has one
row per pattern and one column per operation, in the order add, subtract, multiply.
"""

import numpy as np


def wrap8(value: int) -> int:
    """The int8 two's complement of an integer: the low eight bits, read as signed."""
    return ((value + 128) % 256) - 128


def operands(code: int) -> tuple[int, int]:
    """The two int8 operands of a pattern: its high byte, then its low byte."""
    high, low = code >> 8, code & 0xFF
    return (high - 256 if high >= 128 else high), (low - 256 if low >= 128 else low)


def reference(codes: np.ndarray) -> np.ndarray:
    """Wrapped sum, difference and product of each pair: shape (codes, 3), float64 holding exact integers."""
    rows = []
    for code in codes:
        a, b = operands(int(code))
        rows.append((wrap8(a + b), wrap8(a - b), wrap8(a * b)))
    return np.array(rows, np.float64)
