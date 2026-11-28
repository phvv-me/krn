"""KernelBench level 1, problem 53: the minimum over dimension 1, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """The minimum along axis 1 in float64: exact for every float32 input."""
    return np.min(x.astype(np.float64), axis=1)
