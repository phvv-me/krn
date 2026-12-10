"""GPU MODE problem 2, PrefixSum: the inclusive prefix sum, computed in float64."""

import numpy as np

from tests.bench.common.py.same_size_inputs import prepare as prepare


def reference(x: np.ndarray) -> np.ndarray:
    """cumsum in float64: each entry is the exact sum of the float32 inputs before it, up to one rounding."""
    return np.cumsum(x.astype(np.float64))
