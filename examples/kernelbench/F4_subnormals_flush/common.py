"""Correctness folder F4: the float32 subnormals of both signs, in float64, with no library.

A float32 subnormal is a pattern with a zero exponent field and a nonzero mantissa m: its value is m * 2^-149, which is
exact in float64, and the sign is bit 31. The product with two of a subnormal is exact too. The reference takes the two
code arrays (positive, negative) and has one row per pattern and four columns: the positive copy, the positive product
with two, the negative copy and the negative product with two, as float64.
"""

import numpy as np

SUBNORMAL_QUANTUM = 2.0**-149
MANTISSA_MASK = 0x7FFFFF


def reference(positive: np.ndarray, negative: np.ndarray) -> np.ndarray:
    """The four columns for each subnormal pattern of each sign: shape (codes, 4), float64."""
    up = (positive & MANTISSA_MASK).astype(np.float64) * SUBNORMAL_QUANTUM
    down = -((negative & MANTISSA_MASK).astype(np.float64) * SUBNORMAL_QUANTUM)
    return np.stack([up, 2 * up, down, 2 * down], axis=1)
