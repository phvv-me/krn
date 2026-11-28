"""KernelBench level 1, problem 35 in NumPy: group normalization into eight groups, in float32, on the host."""

import numpy as np
from kbench import setup

EPS, GROUPS = np.float32(1e-5), 8


def group_norm(x: np.ndarray) -> np.ndarray:
    grouped = x.reshape(x.shape[0], GROUPS, -1)
    mean = grouped.mean(axis=2, keepdims=True)
    var = grouped.var(axis=2, keepdims=True)
    return ((grouped - mean) / np.sqrt(var + EPS)).reshape(x.shape)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(group_norm)(x))
