"""Elementary function folder E1, sqrt: square root, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """sqrt(x) in float64."""
    return np.sqrt(x.astype(np.float64))
