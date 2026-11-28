"""Elementary function folder E1, erf: error function, computed in float64 with scipy.special.erf."""

import numpy as np
import scipy.special


def reference(x: np.ndarray) -> np.ndarray:
    """erf(x) in float64."""
    return scipy.special.erf(x.astype(np.float64))
