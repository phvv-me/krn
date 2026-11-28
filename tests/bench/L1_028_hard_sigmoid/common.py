"""KernelBench level 1, problem 28: HardSigmoid, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    v = x.astype(np.float64)
    return np.minimum(np.maximum(v / 6.0 + 0.5, 0.0), 1.0)
