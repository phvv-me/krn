"""KernelBench level 1, problem 93: the cumulative sum of the kept elements along the row, computed in float64."""

import numpy as np


def reference(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The prefix sums of x where the mask is kept (at least one half), in float64."""
    return np.cumsum(x.astype(np.float64) * (mask >= 0.5), axis=1)
