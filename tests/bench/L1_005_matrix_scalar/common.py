"""KernelBench level 1, problem 5: A times the scalar 3.14, computed in float64."""

import numpy as np

SCALAR = 3.14


def reference(a: np.ndarray) -> np.ndarray:
    return a.astype(np.float64) * SCALAR
