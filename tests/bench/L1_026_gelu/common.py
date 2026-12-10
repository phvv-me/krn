"""KernelBench level 1, problem 26: the exact GELU, x * Phi(x) with erf, computed in float64."""

import numpy as np
from scipy.special import erf

from tests.bench.common.py.elementwise import prepare as prepare


def reference(x: np.ndarray) -> np.ndarray:
    """x * (1 + erf(x / sqrt 2)) / 2 in float64: the true value up to the input's float32 rounding."""
    v = x.astype(np.float64)
    return 0.5 * v * (1.0 + erf(v / np.sqrt(2.0)))
