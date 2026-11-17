"""GPU MODE problem 6, 1D convolution: the valid correlation, computed in float64."""

import numpy as np


def reference(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """out[i] = sum_k x[i + k] w[k] over the valid positions, in float64 (np.correlate, which needs no flip)."""
    return np.correlate(x.astype(np.float64), w.astype(np.float64), mode="valid")
