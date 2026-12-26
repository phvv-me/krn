"""The running sum of each row of a matrix, or of a vector, in float64: each entry is the exact sum of the float32
inputs before it, up to one rounding."""

import numpy as np

from tests.bench.common.py.same_size_inputs import prepare as prepare


def reference(x: np.ndarray) -> np.ndarray:
    return np.cumsum(x, axis=-1, dtype=np.float64)
