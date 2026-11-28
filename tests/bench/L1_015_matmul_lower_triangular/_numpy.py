"""KernelBench level 1, problem 15 in NumPy: `np.tril` of the float32 product of two square matrices, on the host."""

import numpy as np
from kbench import setup


def tril_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.tril(np.matmul(a, b))


@setup
def check(data, bench):
    a, b = data.inputs
    data.check(bench(tril_matmul)(a, b))
