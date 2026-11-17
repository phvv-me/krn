"""Elementary function folder E1, exp: e^x, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """exp(x) in float64."""
    return np.exp(x.astype(np.float64))
