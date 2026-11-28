"""Correctness folder M3 (bulk copy and TMA): the input's integer parts, copied, in int64 NumPy arithmetic."""

import numpy as np


def reference(values: np.ndarray) -> np.ndarray:
    """A direct copy of each value's integer part, as float64."""
    return np.floor(values).astype(np.int64).reshape(-1).astype(np.float64)
