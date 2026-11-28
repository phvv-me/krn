"""KernelBench level 1, problem 6: the product C = A @ B with a large K, computed in float64."""

import numpy as np


def reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The product accumulated in float64 over the whole inner dimension, the oracle for a long float32 sum."""
    return np.matmul(a, b, dtype=np.float64)
