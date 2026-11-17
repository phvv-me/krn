"""Elementary function folder E1 in NumPy: expm1 of float32 inputs, on the host."""

import numpy as np
from kbench import setup


def expm1(x: np.ndarray) -> np.ndarray:
    return np.expm1(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(expm1)(x))
