"""Elementary function folder E1 in NumPy: cosh of float32 inputs, on the host."""

import numpy as np
from kbench import setup


def cosh(x: np.ndarray) -> np.ndarray:
    return np.cosh(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(cosh)(x))
