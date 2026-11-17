"""KernelBench level 1, problem 100 in NumPy: the mean of the clamped hinge terms, in float32, on the host."""

import numpy as np
from kbench import setup


def hinge(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    return np.array([np.mean(np.maximum(np.float32(0), np.float32(1) - predictions * targets))], dtype=np.float32)


@setup
def check(data, bench):
    predictions, targets = data.inputs
    data.check(bench(hinge)(predictions, targets))
