"""KernelBench level 1, problem 48 in NumPy: the mean over dimension 1, in float32."""

import numpy as np
from kbench import setup


def mean_over_dim1(x: np.ndarray) -> np.ndarray:
    return np.mean(x, axis=1, dtype=np.float32)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(mean_over_dim1)(x))
