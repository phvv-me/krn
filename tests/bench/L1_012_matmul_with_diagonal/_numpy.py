"""KernelBench level 1, problem 12 in NumPy: the diagonal product as a broadcast row scaling, in float32."""

import numpy as np
from kbench import setup


def diag_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[:, None] * b


@setup
def check(data, bench):
    a, b = data.inputs
    data.check(bench(diag_matmul)(a, b))
