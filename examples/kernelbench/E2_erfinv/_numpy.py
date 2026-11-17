"""Special function folder E2 in NumPy: erfinv from scipy.special (NumPy has none), on the host."""

import numpy as np
import scipy.special
from kbench import setup


def erfinv(x: np.ndarray) -> np.ndarray:
    return scipy.special.erfinv(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(erfinv)(x))
