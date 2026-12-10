"""KernelBench level 1, problem 1: the square product C = A @ B, computed in float64."""

import numpy as np

from tests.bench.common.py.product_panels import prepare as prepare


def reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The product accumulated in float64, so the oracle is the true product up to the inputs' float32 rounding."""
    return np.matmul(a, b, dtype=np.float64)
