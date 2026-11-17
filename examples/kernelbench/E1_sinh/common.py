"""Elementary function folder E1, sinh: hyperbolic sine, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """sinh(x) in float64."""
    return np.sinh(x.astype(np.float64))
