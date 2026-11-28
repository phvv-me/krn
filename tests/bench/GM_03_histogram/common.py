"""GPU MODE problem 3, Histogram: the counts of 256 byte codes, computed exactly with NumPy's bincount."""

import numpy as np


def reference(codes: np.ndarray) -> np.ndarray:
    """The count of each code in [0, 256), as int64: exact, since the codes truncate to integers."""
    return np.bincount(codes.astype(np.int64), minlength=256)
