"""KernelBench level 1, problem 90 in NumPy: `np.cumprod` along the row, in float32, on the host."""

import numpy as np
from kbench import setup


def cumprod_rows(x: np.ndarray) -> np.ndarray:
    return np.cumprod(x, axis=1)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(cumprod_rows)(x))
