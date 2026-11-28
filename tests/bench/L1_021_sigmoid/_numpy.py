"""KernelBench level 1, problem 21 in NumPy: Sigmoid, 1 / (1 + exp(-x)), in float32."""

import numpy as np
from kbench import setup


def sigmoid(x: np.ndarray) -> np.ndarray:
    return np.float32(1) / (np.float32(1) + np.exp(-x))


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(sigmoid)(x))
