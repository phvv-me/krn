"""KernelBench level 1, problem 4 in NumPy: `np.matmul` of a float32 matrix and a vector, on the host, as a column."""

import numpy as np
from kbench import setup


def matvec(a: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.matmul(a, x)[:, None]


@setup
def check(data, bench):
    a, x = data.inputs
    data.check(bench(matvec)(a, x))
