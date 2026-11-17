"""Elementary function folder E1 in NumPy: floor of float32 inputs, on the host."""

import numpy as np
from kbench import setup


def floor(x: np.ndarray) -> np.ndarray:
    return np.floor(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(floor)(x))
