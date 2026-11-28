"""KernelBench level 1, problem 25 in NumPy: Swish, in float32."""

import numpy as np
from kbench import setup


def swish(x: np.ndarray) -> np.ndarray:
    return x / (np.float32(1) + np.exp(-x))


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(swish)(x))
