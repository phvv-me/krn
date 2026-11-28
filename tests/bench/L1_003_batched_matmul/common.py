"""KernelBench level 1, problem 3: the batched product of matrices, computed in float64."""

import numpy as np


def reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Each matrix product of the batch accumulated in float64: the oracle is the true product up to float32
    rounding."""
    return np.matmul(a, b, dtype=np.float64)
