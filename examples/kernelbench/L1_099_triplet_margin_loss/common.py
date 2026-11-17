"""KernelBench level 1, problem 99: the triplet margin loss with margin 1, computed in float64."""

import numpy as np

MARGIN, EPS = 1.0, 1e-6


def reference(anchor: np.ndarray, positive: np.ndarray, negative: np.ndarray) -> np.ndarray:
    """The mean over rows of max(0, d(a, p) - d(a, n) + margin), with d the Euclidean norm of (x - y + eps),
    in float64."""
    a, p, n = (x.astype(np.float64) for x in (anchor, positive, negative))
    d_positive = np.sqrt(np.sum((a - p + EPS) ** 2, axis=1))
    d_negative = np.sqrt(np.sum((a - n + EPS) ** 2, axis=1))
    return np.array([np.mean(np.maximum(d_positive - d_negative + MARGIN, 0.0))])
