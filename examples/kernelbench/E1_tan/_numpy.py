"""Elementary function folder E1 in NumPy: tan of float32 inputs, on the host."""

import numpy as np
from kbench import setup


def tan(x: np.ndarray) -> np.ndarray:
    return np.tan(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(tan)(x))
