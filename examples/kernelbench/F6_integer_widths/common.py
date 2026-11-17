"""Correctness folder F6: the low bits of each byte read as signed and unsigned integers of 2, 4 and 8 bits, no library.

A width of b bits keeps the low b bits of the byte. Unsigned, its value is those bits. Signed, the value is those bits
minus 2^b when the top bit is set (two's complement). The reference has one row per byte and six columns, in the order
i8, u8, i4, u4, i2, u2, as float64.
"""

import numpy as np


def signed(bits: int, value: int) -> int:
    """The two's complement reading of the low `bits` bits of `value`."""
    low = value & ((1 << bits) - 1)
    return low - (1 << bits) if low >= 1 << (bits - 1) else low


def reference(codes: np.ndarray) -> np.ndarray:
    """The six readings of each byte: shape (codes, 6), float64."""
    rows = []
    for code in codes:
        value = int(code)
        rows.append((signed(8, value), value & 0xFF, signed(4, value), value & 0xF, signed(2, value), value & 0x3))
    return np.array(rows, np.float64)
