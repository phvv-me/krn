"""KernelBench level 1, problem 16 in NumPy: `a.T @ b` on the host, float32 in and out."""

import numpy as np
from kbench import setup


def matmul_at_b(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a.T @ b


@setup
def check(data, bench):
    a, b = data.inputs
    data.check(bench(matmul_at_b)(a, b))
