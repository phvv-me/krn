"""KernelBench level 1, problem 88: MinGPT's tanh GELU, computed in float64."""

import numpy as np

from tests.bench.common.py.elementwise import prepare as prepare


def reference(x: np.ndarray) -> np.ndarray:
    """The tanh form in float64, so the check compares against the true value up to the input's float32 rounding."""
    v = x.astype(np.float64)
    return 0.5 * v * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (v + 0.044715 * v**3)))
