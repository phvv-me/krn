"""Elementary function folder E1, cosh: hyperbolic cosine, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """cosh(x) in float64."""
    return np.cosh(x.astype(np.float64))
