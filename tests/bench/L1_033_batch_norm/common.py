"""KernelBench level 1, problem 33: training-mode batch normalization over each channel, computed in float64."""

import numpy as np

EPS = 1e-5


def reference(x: np.ndarray) -> np.ndarray:
    """Each channel shifted by its batch mean and scaled by the biased batch standard deviation, in float64."""
    v = x.astype(np.float64)
    mean = v.mean(axis=(0, 2, 3), keepdims=True)
    var = v.var(axis=(0, 2, 3), keepdims=True)
    return (v - mean) / np.sqrt(var + EPS)
