"""KernelBench level 1, problem 52 in NumPy: `np.argmin` over dimension 1, on the host."""

import numpy as np
from kbench import setup


def argmin_dim1(x: np.ndarray) -> np.ndarray:
    return np.argmin(x, axis=1)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(argmin_dim1)(x))
