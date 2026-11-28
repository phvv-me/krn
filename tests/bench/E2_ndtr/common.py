"""Special function folder E2, ndtr: standard normal cumulative distribution, in float64 with scipy.special.ndtr."""

import numpy as np
import scipy.special


def reference(x: np.ndarray) -> np.ndarray:
    """ndtr(x) in float64."""
    return scipy.special.ndtr(x.astype(np.float64))
