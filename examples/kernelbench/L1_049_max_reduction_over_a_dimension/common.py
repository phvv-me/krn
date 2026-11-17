"""KernelBench level 1, problem 49: the maximum over dimension 1, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """The maximum along axis 1 in float64: exact for every float32 input."""
    return np.max(x.astype(np.float64), axis=1)
