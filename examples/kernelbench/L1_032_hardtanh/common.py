"""KernelBench level 1, problem 32: HardTanh, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    v = x.astype(np.float64)
    return np.clip(v, -1.0, 1.0)
