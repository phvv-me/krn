"""KernelBench level 1, problem 5 in NumPy: A times the scalar 3.14, in float32."""

import numpy as np
from kbench import setup


def matrix_scalar(a: np.ndarray) -> np.ndarray:
    return a * np.float32(3.14)


@setup
def check(data, bench):
    (a,) = data.inputs
    data.check(bench(matrix_scalar)(a))
