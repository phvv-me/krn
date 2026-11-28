"""KernelBench level 1, problem 97 in NumPy: scaled dot-product attention, in float32, on the host."""

import numpy as np
from kbench import setup


def attention(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    scores = np.matmul(q, k.swapaxes(-1, -2)) / np.float32(np.sqrt(q.shape[-1]))
    scores -= scores.max(axis=-1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(axis=-1, keepdims=True)
    return np.matmul(weights, v)


@setup
def check(data, bench):
    q, k, v = data.inputs
    data.check(bench(attention)(q, k, v))
