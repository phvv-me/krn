"""KernelBench level 1, problem 93 in NumPy: the cumulative sum of the masked row, in float32, on the host."""

import numpy as np
from kbench import setup


def masked_cumsum(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.cumsum(x * (mask >= 0.5), axis=1)


@setup
def check(data, bench):
    x, mask = data.inputs
    data.check(bench(masked_cumsum)(x, mask))
