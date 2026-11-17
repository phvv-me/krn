"""KernelBench level 1, problem 94: the mean squared error of two batches, computed in float64."""

import numpy as np


def reference(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """The mean of the squared differences in float64, as a one-element array: the loss is a scalar."""
    difference = predictions.astype(np.float64) - targets.astype(np.float64)
    return np.array([np.mean(difference * difference)])
