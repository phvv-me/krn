"""KernelBench level 1, problem 39: L2 normalization over dimension 1, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    v = x.astype(np.float64)
    return v / np.sqrt(np.sum(v * v, axis=1, keepdims=True))
