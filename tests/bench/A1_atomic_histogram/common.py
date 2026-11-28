"""Correctness folder A1: the histogram of the low bytes of 16-bit patterns, in Python integers, with no library.

Each pattern counts into the bin of its low byte. Every bin receives exactly 256 patterns. The reference has one row
per bin and one column per bin type (u32, float16, bfloat16), all equal, as float64.
"""

import numpy as np

BIN_TYPES = 3


def reference(codes: np.ndarray) -> np.ndarray:
    """The count of each low byte, repeated for each bin type: shape (bins, 3), float64."""
    counts = [0] * 256
    for code in codes:
        counts[int(code) & 0xFF] += 1
    return np.array([[count] * BIN_TYPES for count in counts], np.float64)
