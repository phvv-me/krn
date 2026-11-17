"""Elementary function folder E1, asin: arcsine, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """asin(x) in float64."""
    return np.arcsin(x.astype(np.float64))
