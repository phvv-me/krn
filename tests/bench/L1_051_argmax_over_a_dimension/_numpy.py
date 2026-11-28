"""KernelBench level 1, problem 51 in NumPy: `np.argmax` over dimension 1, on the host."""

import numpy as np
from kbench import setup


def argmax_dim1(x: np.ndarray) -> np.ndarray:
    return np.argmax(x, axis=1)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(argmax_dim1)(x))
