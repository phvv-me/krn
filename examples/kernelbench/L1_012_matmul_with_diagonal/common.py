"""KernelBench level 1, problem 12: C = diag(A) @ B, computed in float64."""

import numpy as np


def reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row i of B scaled by A[i], accumulated in float64: exact for every float32 input."""
    return a.astype(np.float64)[:, None] * b.astype(np.float64)
