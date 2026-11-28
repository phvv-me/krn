"""KernelBench level 1, problem 22 in NumPy: Tanh, tanh(x), in float32."""

import numpy as np
from kbench import setup


def tanh(x: np.ndarray) -> np.ndarray:
    return np.tanh(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(tanh)(x))
