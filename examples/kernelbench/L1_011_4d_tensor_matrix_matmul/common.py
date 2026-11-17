"""KernelBench level 1, problem 11: the 4D tensor-matrix product over the last axis, computed in float64."""

import numpy as np


def reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """einsum bijl,lk->bijk as one matrix product of the flattened leading axes, accumulated in float64."""
    flat = a.reshape(-1, a.shape[3]).astype(np.float64)
    return np.matmul(flat, b.astype(np.float64)).reshape(*a.shape[:3], b.shape[1])
