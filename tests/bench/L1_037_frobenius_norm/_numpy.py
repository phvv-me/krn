"""KernelBench level 1, problem 37 in NumPy: the Frobenius normalization, in float32, on the host."""

import numpy as np
from kbench import setup


def frobenius_normalize(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt(np.sum(x * x))


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(frobenius_normalize)(x))
