"""Elementary function folder E1 in NumPy: log1p of float32 inputs, on the host."""

import numpy as np
from kbench import setup


def log1p(x: np.ndarray) -> np.ndarray:
    return np.log1p(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(log1p)(x))
