"""KernelBench level 1, problem 35: group normalization into eight groups, computed in float64."""

import numpy as np

EPS, GROUPS = 1e-5, 8


def reference(x: np.ndarray) -> np.ndarray:
    """Each (sample, group) shifted by its mean and scaled by its biased standard deviation, in float64."""
    v = x.astype(np.float64)
    grouped = v.reshape(v.shape[0], GROUPS, -1)
    mean = grouped.mean(axis=2, keepdims=True)
    var = grouped.var(axis=2, keepdims=True)
    return ((grouped - mean) / np.sqrt(var + EPS)).reshape(x.shape)
