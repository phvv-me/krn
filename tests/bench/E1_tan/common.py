"""Elementary function folder E1, tan: tangent of radians, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """tan(x) in float64."""
    return np.tan(x.astype(np.float64))
