"""KernelBench level 1, problem 23 in NumPy: the softmax over axis 1, each row shifted by its maximum, in float32."""

import numpy as np
from kbench import setup


def softmax_rows(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(softmax_rows)(x))
