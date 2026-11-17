"""Special function folder E2, j0: Bessel function of the first kind, order 0, in float64 with scipy.special.j0."""

import numpy as np
import scipy.special


def reference(x: np.ndarray) -> np.ndarray:
    """j0(x) in float64."""
    return scipy.special.j0(x.astype(np.float64))
