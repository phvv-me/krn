"""Elementary function folder E1 in NumPy: arctan of float32 inputs, on the host."""

import numpy as np
from kbench import setup


def atan(x: np.ndarray) -> np.ndarray:
    return np.arctan(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(atan)(x))
