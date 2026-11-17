"""GPU MODE problem 7 in NumPy: the transpose, on the host."""

import numpy as np
from kbench import setup


def transpose(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x.T)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(transpose)(x))
