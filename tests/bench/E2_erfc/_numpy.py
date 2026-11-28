"""Special function folder E2 in NumPy: erfc from scipy.special (NumPy has none), on the host."""

import numpy as np
import scipy.special
from kbench import setup


def erfc(x: np.ndarray) -> np.ndarray:
    return scipy.special.erfc(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(erfc)(x))
