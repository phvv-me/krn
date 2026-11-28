"""KernelBench level 1, problem 4: the matrix-vector product, computed in float64."""

import numpy as np


def reference(a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """A @ x accumulated in float64, as a column of M entries."""
    return np.matmul(a.astype(np.float64), x.astype(np.float64))[:, None]
