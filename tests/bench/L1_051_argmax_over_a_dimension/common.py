"""KernelBench level 1, problem 51: the index of the maximum over dimension 1, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """The first index of the maximum along axis 1: exact for every float32 input, since float64 holds it."""
    return np.argmax(x.astype(np.float64), axis=1)
