"""Elementary function folder E1 in NumPy: erf from scipy.special (NumPy has none), on the host."""

import numpy as np
import scipy.special
from kbench import setup


def erf(x: np.ndarray) -> np.ndarray:
    return scipy.special.erf(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(erf)(x))
