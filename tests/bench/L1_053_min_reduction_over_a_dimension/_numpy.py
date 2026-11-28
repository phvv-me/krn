"""KernelBench level 1, problem 53 in NumPy: `np.min` over dimension 1, in float32, on the host."""

import numpy as np
from kbench import setup


def min_dim1(x: np.ndarray) -> np.ndarray:
    return np.min(x, axis=1)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(min_dim1)(x))
