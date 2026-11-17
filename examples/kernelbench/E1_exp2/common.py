"""Elementary function folder E1, exp2: 2 raised to x, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """exp2(x) in float64."""
    return np.exp2(x.astype(np.float64))
