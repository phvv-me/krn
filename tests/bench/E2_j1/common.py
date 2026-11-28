"""Special function folder E2, j1: Bessel function of the first kind, order 1, in float64 with scipy.special.j1."""

import numpy as np
import scipy.special


def reference(x: np.ndarray) -> np.ndarray:
    """j1(x) in float64."""
    return scipy.special.j1(x.astype(np.float64))
