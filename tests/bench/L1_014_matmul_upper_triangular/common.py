"""KernelBench level 1, problem 14: the upper triangle of the product of two square matrices, computed in float64."""

import numpy as np


def reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """triu(A @ B) with the product accumulated in float64: the kept entries are those on or above the diagonal."""
    return np.triu(np.matmul(a, b, dtype=np.float64))
