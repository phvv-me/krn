"""KernelBench level 1, problem 19 in NumPy: ReLU, max(x, 0), in float32."""

import numpy as np
from kbench import setup


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, np.float32(0))


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(relu)(x))
