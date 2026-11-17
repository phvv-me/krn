"""KernelBench level 1, problem 13: the product C = A @ B of two square matrices, computed in float64."""

import numpy as np


def reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The product accumulated in float64: the formula of the problem, whatever the inputs' symmetry."""
    return np.matmul(a, b, dtype=np.float64)
