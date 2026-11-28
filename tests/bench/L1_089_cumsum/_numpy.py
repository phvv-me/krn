"""KernelBench level 1, problem 89 in NumPy: `np.cumsum` along axis 1, float32 in and out, on the host."""

import numpy as np
from kbench import setup


def cumsum_rows(x: np.ndarray) -> np.ndarray:
    return np.cumsum(x, axis=1)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(cumsum_rows)(x))
