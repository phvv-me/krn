"""Elementary function folder E1 in NumPy: arcsin of float32 inputs, on the host."""

import numpy as np
from kbench import setup


def asin(x: np.ndarray) -> np.ndarray:
    return np.arcsin(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(asin)(x))
