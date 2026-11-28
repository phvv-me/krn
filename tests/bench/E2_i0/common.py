"""Special function folder E2, i0: modified Bessel function of order 0, computed in float64 with scipy.special.i0."""

import numpy as np
import scipy.special


def reference(x: np.ndarray) -> np.ndarray:
    """i0(x) in float64."""
    return scipy.special.i0(x.astype(np.float64))
