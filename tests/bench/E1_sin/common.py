"""Elementary function folder E1, sin: sine of radians, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """sin(x) in float64."""
    return np.sin(x.astype(np.float64))
