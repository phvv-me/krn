"""KernelBench level 1, problem 8: the product C = A @ B of irregular shapes, computed in float64."""

import numpy as np


def reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The product accumulated in float64, so the oracle is the true product up to the inputs' float32 rounding."""
    return np.matmul(a, b, dtype=np.float64)
