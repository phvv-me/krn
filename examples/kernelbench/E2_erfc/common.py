"""Special function folder E2, erfc: complementary error function, computed in float64 with scipy.special.erfc."""

import numpy as np
import scipy.special


def reference(x: np.ndarray) -> np.ndarray:
    """erfc(x) in float64."""
    return scipy.special.erfc(x.astype(np.float64))
