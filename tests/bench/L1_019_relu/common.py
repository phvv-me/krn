"""KernelBench level 1, problem 19: ReLU, max(x, 0), computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """max(x, 0) in float64: exact for every float32 input."""
    return np.maximum(x.astype(np.float64), 0.0)
