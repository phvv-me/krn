"""Elementary function folder E1, log2: base-2 logarithm, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """log2(x) in float64."""
    return np.log2(x.astype(np.float64))
