"""KernelBench level 1, problem 48: the mean over dimension 1, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    return np.mean(x.astype(np.float64), axis=1)
