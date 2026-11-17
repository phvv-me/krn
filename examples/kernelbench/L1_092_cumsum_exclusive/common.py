"""KernelBench level 1, problem 92: the exclusive cumulative sum along the row, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """Prefix sums of each row before its own element, in float64: the first column is zero."""
    inclusive = np.cumsum(x.astype(np.float64), axis=1)
    return np.concatenate([np.zeros((x.shape[0], 1)), inclusive[:, :-1]], axis=1)
