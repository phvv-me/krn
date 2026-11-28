"""KernelBench level 1, problem 31: ELU, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    v = x.astype(np.float64)
    return np.where(v > 0, v, np.expm1(v))
