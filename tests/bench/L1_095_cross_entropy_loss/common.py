"""KernelBench level 1, problem 95: the cross entropy loss over rows of logits, computed in float64."""

import numpy as np


def reference(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """The mean over rows of logsumexp(x) minus x at the row's class, in float64, as a one-element array. The class of a
    row is floor(u times the number of classes), clipped to the last class."""
    x = logits.astype(np.float64)
    labels = np.minimum(np.floor(targets.astype(np.float64) * x.shape[1]).astype(np.int64), x.shape[1] - 1)
    shifted = x - x.max(axis=1, keepdims=True)
    logsumexp = np.log(np.exp(shifted).sum(axis=1))
    picked = shifted[np.arange(x.shape[0]), labels]
    return np.array([np.mean(logsumexp - picked)])
