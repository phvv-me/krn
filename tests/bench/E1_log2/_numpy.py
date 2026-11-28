"""Elementary function folder E1 in NumPy: log2 of float32 inputs, on the host."""

import numpy as np
from kbench import setup


def log2(x: np.ndarray) -> np.ndarray:
    return np.log2(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(log2)(x))
