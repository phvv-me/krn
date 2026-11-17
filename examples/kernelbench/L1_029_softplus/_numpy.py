"""KernelBench level 1, problem 29 in NumPy: Softplus, in float32."""

import numpy as np
from kbench import setup


def softplus(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, np.float32(0)) + np.log1p(np.exp(-np.abs(x)))


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(softplus)(x))
