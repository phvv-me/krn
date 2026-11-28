"""KernelBench level 1, problem 20 in NumPy: Leaky ReLU, max(x, 0.01 x), in float32."""

import numpy as np
from kbench import setup


def leaky_relu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0, x, np.float32(0.01) * x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(leaky_relu)(x))
