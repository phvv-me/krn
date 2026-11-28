"""Correctness folder U1: UTF-8 of every two-byte row, from Python's own decoder, with no library beyond `bytes.decode`.

A row is two bytes, high then low. Python's decoder gives the row's first invalid byte (UnicodeDecodeError.start) or,
when the row is valid, its code-point count. The reference has one row per pattern in the columns first invalid byte
(4294967295 when valid), validity (1 or 0) and code-point count (0 when invalid).
"""

import numpy as np

NONE = 0xFFFFFFFF


def rows_of(codes: np.ndarray) -> np.ndarray:
    """The two bytes of each pattern, high byte first: shape (rows, 2), uint8."""
    return np.stack([codes >> 8, codes & 0xFF], axis=1).astype(np.uint8)


def reference(codes: np.ndarray) -> np.ndarray:
    rows = []
    for pair in rows_of(codes.astype(np.uint16)):
        try:
            count = len(bytes(pair).decode("utf-8"))
            rows.append((NONE, 1, count))
        except UnicodeDecodeError as error:
            rows.append((error.start, 0, 0))
    return np.array(rows, np.float64)
