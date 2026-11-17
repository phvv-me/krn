"""KernelBench level 1, problem 30 in NumPy: Softsign, in float32."""

import numpy as np
from kbench import setup


def softsign(x: np.ndarray) -> np.ndarray:
    return x / (np.float32(1) + np.abs(x))


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(softsign)(x))
