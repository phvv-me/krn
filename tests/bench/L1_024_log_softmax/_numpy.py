"""KernelBench level 1, problem 24 in NumPy: the log softmax of each row, in float32, on the host."""

import numpy as np
from kbench import setup


def log_softmax_rows(x: np.ndarray) -> np.ndarray:
    shifted = x - x.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(log_softmax_rows)(x))
