"""KernelBench level 1, problem 29: Softplus, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    v = x.astype(np.float64)
    return np.maximum(v, 0.0) + np.log1p(np.exp(-np.abs(v)))
