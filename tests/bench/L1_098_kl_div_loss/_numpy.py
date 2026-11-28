"""KernelBench level 1, problem 98 in NumPy: the batchmean KL divergence of normalized rows, in float32, on the host."""

import numpy as np
from kbench import setup


def kl_batchmean(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    p = predictions / predictions.sum(axis=1, keepdims=True)
    t = targets / targets.sum(axis=1, keepdims=True)
    return np.array([np.sum(t * (np.log(t) - np.log(p))) / p.shape[0]], dtype=np.float32)


@setup
def check(data, bench):
    predictions, targets = data.inputs
    data.check(bench(kl_batchmean)(predictions, targets))
