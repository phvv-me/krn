"""Elementary function folder E1, expm1: e^x - 1, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """expm1(x) in float64."""
    return np.expm1(x.astype(np.float64))
