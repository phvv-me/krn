"""Special function folder E2, i1: modified Bessel function of order 1, computed in float64 with scipy.special.i1."""

import numpy as np
import scipy.special


def reference(x: np.ndarray) -> np.ndarray:
    """i1(x) in float64."""
    return scipy.special.i1(x.astype(np.float64))
