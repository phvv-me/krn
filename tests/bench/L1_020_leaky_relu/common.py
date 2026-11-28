"""KernelBench level 1, problem 20: Leaky ReLU with negative slope 0.01, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """x for x > 0, else 0.01 * x, in float64."""
    v = x.astype(np.float64)
    return np.where(v > 0.0, v, 0.01 * v)
