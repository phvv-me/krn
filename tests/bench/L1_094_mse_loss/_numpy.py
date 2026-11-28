"""KernelBench level 1, problem 94 in NumPy: the mean squared error, in float32, on the host."""

import numpy as np
from kbench import setup


def mse(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    difference = predictions - targets
    return np.array([np.mean(difference * difference)], dtype=np.float32)


@setup
def check(data, bench):
    predictions, targets = data.inputs
    data.check(bench(mse)(predictions, targets))
