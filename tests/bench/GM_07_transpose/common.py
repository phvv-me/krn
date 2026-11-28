"""GPU MODE problem 7, Transpose: the transpose of the matrix, exact."""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """The transpose, copied exactly: a float32 move has no rounding."""
    return np.ascontiguousarray(x.T)
