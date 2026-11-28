"""Special function folder E2, gamma: the gamma function, computed in float64 with scipy.special.gamma."""

import numpy as np
import scipy.special


def reference(x: np.ndarray) -> np.ndarray:
    """gamma(x) in float64."""
    return scipy.special.gamma(x.astype(np.float64))
