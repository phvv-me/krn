"""KernelBench level 1, problem 38: L1 normalization over dimension 1, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    v = x.astype(np.float64)
    return v / np.mean(np.abs(v), axis=1, keepdims=True)
