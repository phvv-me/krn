"""KernelBench level 1, problem 98: the Kullback-Leibler divergence with batchmean, computed in float64."""

import numpy as np


def _distributions(x: np.ndarray) -> np.ndarray:
    """Each row scaled to sum to one, in float64."""
    v = x.astype(np.float64)
    return v / v.sum(axis=1, keepdims=True)


def reference(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """The sum of t (log t - log p) over every entry, divided by the batch size, as a one-element array."""
    p, t = _distributions(predictions), _distributions(targets)
    return np.array([np.sum(t * (np.log(t) - np.log(p))) / p.shape[0]])
