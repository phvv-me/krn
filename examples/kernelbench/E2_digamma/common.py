"""Special function folder E2, digamma: log derivative of the gamma function, in float64 with scipy.special.digamma."""

import numpy as np
import scipy.special


def reference(x: np.ndarray) -> np.ndarray:
    """digamma(x) in float64."""
    return scipy.special.digamma(x.astype(np.float64))
