"""Special function folder E2 in NumPy: i0e from scipy.special, on the host."""

import numpy as np
import scipy.special
from kbench import setup


def i0e(x: np.ndarray) -> np.ndarray:
    return scipy.special.i0e(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(i0e)(x))
