"""KernelBench level 1, problem 40 in NumPy: the mean and population variance over the three trailing axes, eps 1e-5, on
the host, float32 in and out."""

import numpy as np
from kbench import setup


def layer_norm(x: np.ndarray) -> np.ndarray:
    centered = x - x.mean(axis=(1, 2, 3), keepdims=True)
    return centered / np.sqrt(x.var(axis=(1, 2, 3), keepdims=True) + 1e-5)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(layer_norm)(x))
