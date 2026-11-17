"""KernelBench level 1, problem 100: the hinge loss, computed in float64."""

import numpy as np


def reference(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """The mean of max(0, 1 - p t) in float64, as a one-element array."""
    return np.array([np.mean(np.maximum(0.0, 1.0 - predictions.astype(np.float64) * targets.astype(np.float64)))])
