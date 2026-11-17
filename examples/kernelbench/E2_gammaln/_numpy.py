"""Special function folder E2 in NumPy: gammaln from scipy.special (NumPy has none), on the host."""

import numpy as np
import scipy.special
from kbench import setup


def gammaln(x: np.ndarray) -> np.ndarray:
    return scipy.special.gammaln(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(gammaln)(x))
