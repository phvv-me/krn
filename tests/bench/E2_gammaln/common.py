"""Special function folder E2, gammaln: log of the absolute gamma function, in float64 with scipy.special.gammaln."""

import numpy as np
import scipy.special


def reference(x: np.ndarray) -> np.ndarray:
    """gammaln(x) in float64."""
    return scipy.special.gammaln(x.astype(np.float64))
