"""KernelBench level 1, problem 52: the index of the minimum over dimension 1, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """The first index of the minimum along axis 1: exact for every float32 input, since float64 holds it."""
    return np.argmin(x.astype(np.float64), axis=1)
