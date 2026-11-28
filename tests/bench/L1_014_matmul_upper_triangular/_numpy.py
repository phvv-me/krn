"""KernelBench level 1, problem 14 in NumPy: `np.triu` of the float32 product of two square matrices, on the host."""

import numpy as np
from kbench import setup


def triu_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.triu(np.matmul(a, b))


@setup
def check(data, bench):
    a, b = data.inputs
    data.check(bench(triu_matmul)(a, b))
