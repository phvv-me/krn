"""Correctness folder F7 (packed pairs): the two 16-bit lanes of an i16x2 and a u16x2 word, read and repacked in closed
form.

A word holds two 16-bit lanes, the first lowest. The word of code c (a 16-bit pattern) has lane 0 = c and lane 1 =
PARTNER(c) = c * 40503 mod 2^16. The multiplier is odd, so PARTNER is a bijection: every 16-bit value is lane 0 of one
row and lane 1 of another. The full product of two 16-bit lanes (2^32 words) is not run: it is 16 GiB of input and as
much output. A lane reads as unsigned (u16x2) or as two's complement (i16x2). Each row holds the two lanes of the
unsigned reading, the unsigned word again, the two lanes of the signed reading and the word again: six float64 columns,
exact.
"""

import numpy as np

MULTIPLIER = 40503


def partner(code: int) -> int:
    """The second lane of the word of `code`: a bijection of the 16-bit values, so no value repeats in a lane."""
    return code * MULTIPLIER % (1 << 16)


def lanes(word: int, signed: bool) -> list[int]:
    """The two 16-bit lanes of a word, the first lowest, each read as two's complement when `signed`."""
    values = [(word >> (16 * lane)) & 0xFFFF for lane in range(2)]
    return [value - (1 << 16) if signed and value >= 1 << 15 else value for value in values]


def reference(codes: np.ndarray) -> np.ndarray:
    """The lanes and repacked word of each code, in the order u16 lanes, u16 word, i16 lanes, i16 word: (codes, 6)."""
    rows = []
    for code in codes.tolist():
        word = code | (partner(code) << 16)
        rows.append([*lanes(word, False), word, *lanes(word, True), word])
    return np.array(rows, np.float64)
