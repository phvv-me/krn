"""KernelBench level 1, the reductions over dimension 1, in float64, which holds every float32 exactly."""

import numpy as np


def reference(x: np.ndarray, op: str) -> np.ndarray:
    return getattr(np, op)(x.astype(np.float64), axis=1)
