"""KernelBench level 1, problem 33 in NumPy: training-mode batch norm over each channel, in float32, on the host."""

import numpy as np
from kbench import setup

EPS = np.float32(1e-5)


def batch_norm(x: np.ndarray) -> np.ndarray:
    mean = x.mean(axis=(0, 2, 3), keepdims=True)
    var = x.var(axis=(0, 2, 3), keepdims=True)
    return (x - mean) / np.sqrt(var + EPS)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(batch_norm)(x))
