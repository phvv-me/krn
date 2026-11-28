"""KernelBench level 1, problem 15: the lower triangle of the product of two square matrices, computed in float64."""

import numpy as np


def reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """tril(A @ B) with the product accumulated in float64: the kept entries are those on or below the diagonal."""
    return np.tril(np.matmul(a, b, dtype=np.float64))
