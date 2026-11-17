"""KernelBench level 1, problem 25: Swish, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    v = x.astype(np.float64)
    return v / (1.0 + np.exp(-v))
