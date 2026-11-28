"""KernelBench level 1, problem 90: the cumulative product along the row, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """The running product of each row in float64, the oracle for a float32 scan."""
    return np.cumprod(x.astype(np.float64), axis=1)
