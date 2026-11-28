"""Special function folder E2 in NumPy: j0 from scipy.special (NumPy has none), on the host."""

import numpy as np
import scipy.special
from kbench import setup


def j0(x: np.ndarray) -> np.ndarray:
    return scipy.special.j0(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(j0)(x))
