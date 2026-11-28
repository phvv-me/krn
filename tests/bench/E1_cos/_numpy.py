"""Elementary function folder E1 in NumPy: cos of float32 inputs, on the host."""

import numpy as np
from kbench import setup


def cos(x: np.ndarray) -> np.ndarray:
    return np.cos(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(cos)(x))
