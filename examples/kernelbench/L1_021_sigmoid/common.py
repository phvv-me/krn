"""KernelBench level 1, problem 21: the logistic sigmoid, 1 / (1 + e^-x), computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """1 / (1 + exp(-x)) in float64."""
    v = x.astype(np.float64)
    return 1.0 / (1.0 + np.exp(-v))
