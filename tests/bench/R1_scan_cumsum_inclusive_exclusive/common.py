"""Correctness folder R1: inclusive and exclusive cumulative sums of int32 values, in Python integers, with no library.

Each pattern k is the int32 word of k times 2654435761 modulo 2^32. The inclusive sum at position i is the exact Python
sum of the values up to i, reduced to int32 by two's complement, and the exclusive sum is the inclusive sum less the
value. The reference has one row per element, in the columns inclusive and exclusive, as float64 holding exact integers.
"""

import numpy as np

MULTIPLIER = 2654435761


def wrap32(value: int) -> int:
    """The int32 two's complement of an integer: the low 32 bits, read as signed."""
    return ((value + 2**31) % 2**32) - 2**31


def values_of(codes: np.ndarray) -> list[int]:
    """The int32 word of each pattern: its product with the odd multiplier, modulo 2^32, read as signed."""
    return [wrap32((int(k) * MULTIPLIER) % 2**32) for k in codes]


def reference(codes: np.ndarray) -> np.ndarray:
    values = values_of(codes)
    running, rows = 0, []
    for value in values:
        exclusive = wrap32(running)
        running = wrap32(running + value)
        rows.append((running, exclusive))
    return np.array(rows, np.float64)
