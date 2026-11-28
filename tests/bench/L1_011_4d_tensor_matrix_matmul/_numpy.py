"""KernelBench level 1, problem 11 in NumPy: `np.einsum` of a 4D tensor with a matrix over the last axis, in float32."""

import numpy as np
from kbench import setup


def tensor_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("bijl,lk->bijk", a, b)


@setup
def check(data, bench):
    a, b = data.inputs
    data.check(bench(tensor_matmul)(a, b))
