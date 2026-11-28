"""Special function folder E2 in NumPy: j1 from scipy.special (NumPy has none), on the host."""

import numpy as np
import scipy.special
from kbench import setup


def j1(x: np.ndarray) -> np.ndarray:
    return scipy.special.j1(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(j1)(x))
