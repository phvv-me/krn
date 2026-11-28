"""KernelBench level 1, problem 91: the reverse cumulative sum along the row, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """Suffix sums of each row in float64: flip, accumulate, flip back."""
    return np.cumsum(x.astype(np.float64)[:, ::-1], axis=1)[:, ::-1]
