"""Elementary function folder E1 in NumPy: log of float32 inputs, on the host."""

import numpy as np
from kbench import setup


def log(x: np.ndarray) -> np.ndarray:
    return np.log(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(log)(x))
