"""Special function folder E2, erfinv: inverse error function, computed in float64 with scipy.special.erfinv."""

import numpy as np
import scipy.special


def reference(x: np.ndarray) -> np.ndarray:
    """erfinv(x) in float64."""
    return scipy.special.erfinv(x.astype(np.float64))
