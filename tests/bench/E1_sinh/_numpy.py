"""Elementary function folder E1 in NumPy: sinh of float32 inputs, on the host."""

import numpy as np
from kbench import setup


def sinh(x: np.ndarray) -> np.ndarray:
    return np.sinh(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(sinh)(x))
