"""Elementary function folder E1 in NumPy: sqrt of float32 inputs, on the host."""

import numpy as np
from kbench import setup


def sqrt(x: np.ndarray) -> np.ndarray:
    return np.sqrt(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(sqrt)(x))
