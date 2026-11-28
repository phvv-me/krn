"""GPU MODE problem 1 in NumPy: the elementwise sum of two float32 vectors, on the host."""

import numpy as np
from kbench import setup


def vector_add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a + b


@setup
def check(data, bench):
    a, b = data.inputs
    data.check(bench(vector_add)(a, b))
