"""GPU MODE problem 2 in NumPy: the inclusive prefix sum in float32, on the host."""

import numpy as np
from kbench import setup


def prefix_sum(x: np.ndarray) -> np.ndarray:
    return np.cumsum(x, dtype=np.float32)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(prefix_sum)(x))
