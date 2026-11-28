"""KernelBench level 1, problem 91 in NumPy: the reverse cumulative sum along the row, in float32, on the host."""

import numpy as np
from kbench import setup


def cumsum_reverse(x: np.ndarray) -> np.ndarray:
    return np.cumsum(x[:, ::-1], axis=1)[:, ::-1]


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(cumsum_reverse)(x))
