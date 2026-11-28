"""KernelBench level 1, problem 95 in NumPy: the cross entropy loss of float32 logits, on the host."""

import numpy as np
from kbench import setup


def cross_entropy(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    labels = np.minimum(np.floor(targets * logits.shape[1]).astype(np.int64), logits.shape[1] - 1)
    shifted = logits - logits.max(axis=1, keepdims=True)
    logsumexp = np.log(np.exp(shifted).sum(axis=1))
    picked = shifted[np.arange(logits.shape[0]), labels]
    return np.array([np.mean(logsumexp - picked)], dtype=np.float32)


@setup
def check(data, bench):
    logits, targets = data.inputs
    data.check(bench(cross_entropy)(logits, targets))
