"""Special function folder E2 in NumPy: i1 from scipy.special, on the host."""

import numpy as np
import scipy.special
from kbench import setup


def i1(x: np.ndarray) -> np.ndarray:
    return scipy.special.i1(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(i1)(x))
