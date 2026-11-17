"""Elementary function folder E1, log1p: log(1 + x), computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """log1p(x) in float64."""
    return np.log1p(x.astype(np.float64))
