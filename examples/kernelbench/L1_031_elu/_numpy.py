"""KernelBench level 1, problem 31 in NumPy: ELU, in float32."""

import numpy as np
from kbench import setup


def elu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0, x, np.expm1(x))


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(elu)(x))
