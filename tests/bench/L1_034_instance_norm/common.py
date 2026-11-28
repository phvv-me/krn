"""KernelBench level 1, problem 34: instance normalization of each (sample, channel) plane, computed in float64."""

import numpy as np

EPS = 1e-5


def reference(x: np.ndarray) -> np.ndarray:
    """Each plane shifted by its mean and scaled by its biased standard deviation, in float64."""
    v = x.astype(np.float64)
    mean = v.mean(axis=(2, 3), keepdims=True)
    var = v.var(axis=(2, 3), keepdims=True)
    return (v - mean) / np.sqrt(var + EPS)
