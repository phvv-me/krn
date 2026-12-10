"""KernelBench level 1, problem 97: scaled dot-product attention, computed in float64."""

import numpy as np

from tests.bench.common.py.same_size_inputs import prepare as prepare


def reference(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """softmax(q k^T / sqrt(E)) v over the last two axes, with the scores and the softmax in float64."""
    q64, k64, v64 = (x.astype(np.float64) for x in (q, k, v))
    scores = np.matmul(q64, k64.swapaxes(-1, -2)) / np.sqrt(q.shape[-1])
    scores -= scores.max(axis=-1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(axis=-1, keepdims=True)
    return np.matmul(weights, v64)
