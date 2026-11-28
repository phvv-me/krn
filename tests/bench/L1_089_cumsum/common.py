"""KernelBench level 1, problem 89: the cumulative sum along the row axis, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """The prefix sum of each row in float64, so the oracle is the true prefix up to the input's float32 rounding."""
    return np.cumsum(x, axis=1, dtype=np.float64)
