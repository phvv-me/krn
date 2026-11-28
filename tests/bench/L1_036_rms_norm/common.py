"""KernelBench level 1, problem 36: RMS normalization over the feature axis, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    v = x.astype(np.float64)
    return v / np.sqrt(np.mean(v * v, axis=1, keepdims=True) + 1e-5)
