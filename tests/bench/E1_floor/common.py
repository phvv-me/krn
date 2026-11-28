"""Elementary function folder E1, floor: largest integer not above x, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """floor(x) in float64."""
    return np.floor(x.astype(np.float64))
