"""KernelBench level 1, problem 10: the product of a 3D tensor with a matrix, computed in float64."""

import numpy as np


def reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """A @ B over the last axis of A, accumulated in float64: the oracle is the true product up to float32 rounding."""
    return np.matmul(a, b, dtype=np.float64)
