"""Special function folder E2 in NumPy: expit from scipy.special (NumPy has none), on the host."""

import numpy as np
import scipy.special
from kbench import setup


def expit(x: np.ndarray) -> np.ndarray:
    return scipy.special.expit(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(expit)(x))
