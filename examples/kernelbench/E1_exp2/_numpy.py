"""Elementary function folder E1 in NumPy: exp2 of float32 inputs, on the host."""

import numpy as np
from kbench import setup


def exp2(x: np.ndarray) -> np.ndarray:
    return np.exp2(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(exp2)(x))
