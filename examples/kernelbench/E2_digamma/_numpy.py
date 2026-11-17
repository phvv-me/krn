"""Special function folder E2 in NumPy: digamma from scipy.special (NumPy has none), on the host."""

import numpy as np
import scipy.special
from kbench import setup


def digamma(x: np.ndarray) -> np.ndarray:
    return scipy.special.digamma(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(digamma)(x))
