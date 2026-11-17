"""Special function folder E2, i0e: scaled modified Bessel of order 0, computed in float64 with scipy.special.i0e."""

import numpy as np
import scipy.special


def reference(x: np.ndarray) -> np.ndarray:
    """i0e(x) in float64."""
    return scipy.special.i0e(x.astype(np.float64))
