"""Special function folder E2 in NumPy: i0 from scipy.special, on the host."""

import numpy as np
import scipy.special
from kbench import setup


def i0(x: np.ndarray) -> np.ndarray:
    return scipy.special.i0(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(i0)(x))
