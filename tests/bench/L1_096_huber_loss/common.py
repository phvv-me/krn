"""KernelBench level 1, problem 96: the smooth L1 loss with beta 1, computed in float64."""

import numpy as np


def reference(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """The mean of 0.5 d^2 below one and |d| - 0.5 at or above it, in float64, as a one-element array."""
    d = np.abs(predictions.astype(np.float64) - targets.astype(np.float64))
    return np.array([np.mean(np.where(d < 1.0, 0.5 * d * d, d - 0.5))])
