"""KernelBench level 1, problem 96 in NumPy: `np.mean` of the smooth L1 terms, in float32, on the host."""

import numpy as np
from kbench import setup


def huber(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    d = np.abs(predictions - targets)
    return np.array([np.mean(np.where(d < 1, np.float32(0.5) * d * d, d - np.float32(0.5)))], dtype=np.float32)


@setup
def check(data, bench):
    predictions, targets = data.inputs
    data.check(bench(huber)(predictions, targets))
