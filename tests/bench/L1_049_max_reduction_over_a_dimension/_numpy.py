"""KernelBench level 1, problem 49 in NumPy: `np.max` over dimension 1, in float32, on the host."""

import numpy as np
from kbench import setup


def max_dim1(x: np.ndarray) -> np.ndarray:
    return np.max(x, axis=1)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(max_dim1)(x))
