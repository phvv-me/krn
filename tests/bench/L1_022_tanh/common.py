"""KernelBench level 1, problem 22: the hyperbolic tangent, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """tanh(x) in float64."""
    return np.tanh(x.astype(np.float64))
