"""KernelBench level 1, problem 92 in NumPy: the exclusive cumulative sum along the row, in float32, on the host."""

import numpy as np
from kbench import setup


def cumsum_exclusive(x: np.ndarray) -> np.ndarray:
    inclusive = np.cumsum(x, axis=1)
    return np.concatenate([np.zeros((x.shape[0], 1), x.dtype), inclusive[:, :-1]], axis=1)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(cumsum_exclusive)(x))
