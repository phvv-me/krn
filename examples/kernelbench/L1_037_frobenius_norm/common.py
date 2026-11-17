"""KernelBench level 1, problem 37: the Frobenius norm normalization, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """x divided by the square root of its sum of squares over every element, in float64."""
    v = x.astype(np.float64)
    return v / np.sqrt(np.sum(v * v))
