"""Elementary function folder E1, cos: cosine of radians, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """cos(x) in float64."""
    return np.cos(x.astype(np.float64))
