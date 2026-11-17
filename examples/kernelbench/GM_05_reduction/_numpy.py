"""GPU MODE problem 5 in NumPy: the sum in float32, on the host."""

import numpy as np
from kbench import setup


def total(x: np.ndarray) -> np.ndarray:
    return np.array([x.sum(dtype=np.float32)], np.float32)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(total)(x))
