"""Special function folder E2, expit: logistic sigmoid, computed in float64 with scipy.special.expit."""

import numpy as np
import scipy.special


def reference(x: np.ndarray) -> np.ndarray:
    """expit(x) in float64."""
    return scipy.special.expit(x.astype(np.float64))
