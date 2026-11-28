"""KernelBench level 1, problem 47 in NumPy: `np.sum` over axis 1 with keepdims, float32 in and out, on the host."""

import numpy as np
from kbench import setup


def sum_over_dim1(x: np.ndarray) -> np.ndarray:
    return np.sum(x, axis=1, keepdims=True)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(sum_over_dim1)(x))
