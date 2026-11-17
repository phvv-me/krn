"""Elementary function folder E1, acos: arccosine, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """acos(x) in float64."""
    return np.arccos(x.astype(np.float64))
