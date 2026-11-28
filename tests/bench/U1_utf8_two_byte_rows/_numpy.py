"""Correctness folder U1 in NumPy: the closed form of Unicode's well-formed two-byte table (Table 3-7), vectorized
over the rows, checked against the Python decoder of common.py on every row."""

import numpy as np
from kbench import setup

NONE = 0xFFFFFFFF


def _continuation(x: np.ndarray) -> np.ndarray:
    return (x >= 0x80) & (x <= 0xBF)


def two_byte(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The first invalid byte (NONE when valid), the validity and the code-point count of each two-byte row."""
    a, b = rows[:, 0].astype(np.int64), rows[:, 1].astype(np.int64)
    ascii_a = a < 0x80
    lead2 = (a >= 0xC2) & (a <= 0xDF)
    first = np.select([ascii_a & (b < 0x80), ascii_a, lead2 & _continuation(b)], [NONE, 1, NONE], default=0)
    valid = first == NONE
    count = np.where(valid, np.where(ascii_a, 2, 1), 0)
    return first, valid, count


@setup
def check(data):
    (codes,) = data.inputs
    rows = np.stack([codes >> 8, codes & 0xFF], axis=1).astype(np.uint8)
    first, valid, count = two_byte(rows)
    data.check(np.stack([first, valid, count], axis=1).astype(np.float64))
