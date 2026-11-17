"""Correctness folder F7 (packed quads): the four 8-bit lanes of a u8x4 and an i8x4 word, read and repacked in closed
form.

A word holds four 8-bit lanes, the first lane lowest. The word of code c (a 16-bit pattern) has lane 0 = c & 0xFF and
lane 1 = c >> 8, so the 65536 codes are every pair of two 8-bit elements, and lanes 2 and 3 are the complements of
lanes 0 and 1. A lane reads as unsigned (u8x4) or as two's complement (i8x4). Each row holds the four lanes of the
unsigned reading, the unsigned word again, the four lanes of the signed reading and the word again: ten float64
columns, exact.
"""

import numpy as np


def lanes(word: int, signed: bool) -> list[int]:
    """The four 8-bit lanes of a word, the first lowest, each read as two's complement when `signed`."""
    values = [(word >> (8 * lane)) & 0xFF for lane in range(4)]
    return [value - 256 if signed and value >= 128 else value for value in values]


def reference(codes: np.ndarray) -> np.ndarray:
    """The lanes and the repacked word of each code, in the order u8 lanes, u8 word, i8 lanes, i8 word: (codes, 10)."""
    rows = []
    for code in codes.tolist():
        word = code | ((code ^ 0xFFFF) << 16)
        rows.append([*lanes(word, False), word, *lanes(word, True), word])
    return np.array(rows, np.float64)
