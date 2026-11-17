"""Elementary function folder E1, atan: arctangent, computed in float64."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """atan(x) in float64."""
    return np.arctan(x.astype(np.float64))
