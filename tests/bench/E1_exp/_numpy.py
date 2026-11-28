"""Elementary function folder E1 in NumPy: exp of float32 inputs, on the host."""

import numpy as np
from kbench import setup


def exp(x: np.ndarray) -> np.ndarray:
    return np.exp(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(exp)(x))
