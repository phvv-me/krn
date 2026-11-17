"""Correctness folder F1 (integers): the two conversions of each 16-bit pattern in exact integers, with no library.

The narrowing keeps the low eight bits of the unsigned pattern, read as int8. The rounding reads the pattern as int16
and rounds its value to float16's eleven significant bits, ties to even: a value of magnitude below 2^11 is exact, and
above it the quantum is 2^(e - 10), with e the binade of the value. The reference has one row per pattern and one column
per conversion, as float64.
"""

import numpy as np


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


def reference(codes: np.ndarray) -> np.ndarray:
    """The narrowed int8 and the float16 rounding of each pattern's int16 value: shape (codes, 2), float64."""
    return np.array([(narrow(int(code)), round_to_float16(signed16(int(code)))) for code in codes], np.float64)
