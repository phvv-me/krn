"""Elementary function folder E1, log: natural logarithm, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """log(x) in float64."""
    return np.log(x.astype(np.float64))
