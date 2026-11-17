"""KernelBench level 1, problem 1 in float64: the square product C = A @ B, computed in float64."""

import numpy as np


def reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The product accumulated in float64 by NumPy's host BLAS, the oracle the float64 routes are checked against."""
    return np.matmul(a, b)
