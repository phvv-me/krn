"""Correctness folder F7 (packed float words): the two 16-bit lanes of an f16x2 and a bf16x2 word, copied bit for bit.

A word holds two 16-bit float lanes, the first lowest. The words are those of F7_packed_pairs: lane 0 is each 16-bit
code and lane 1 its partner, so every 16-bit pattern is a lane once. A float word is loaded, stored and copied; krn
refuses to unpack it (no lane arithmetic on a word whose lanes are floats). A copy must return the same 32 bits, so
each row holds the input word in both columns, as float64, which is exact for a 32-bit integer.
"""

import numpy as np

MULTIPLIER = 40503


def reference(codes: np.ndarray) -> np.ndarray:
    """The word of each code, once per copy (f16x2, bf16x2): shape (codes, 2), float64, exact."""
    partners = (codes.astype(np.uint64) * MULTIPLIER) & 0xFFFF
    words = (codes.astype(np.uint64) | (partners << 16)).astype(np.float64)
    return np.stack([words, words], axis=1)
