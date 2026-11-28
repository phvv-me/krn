"""Elementary function folder E1 in NumPy: arccos of float32 inputs, on the host."""

import numpy as np
from kbench import setup


def acos(x: np.ndarray) -> np.ndarray:
    return np.arccos(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(acos)(x))
