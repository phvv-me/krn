"""Elementary function folder E1 in NumPy: sin of float32 inputs, on the host."""

import numpy as np
from kbench import setup


def sin(x: np.ndarray) -> np.ndarray:
    return np.sin(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(sin)(x))
