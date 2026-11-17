"""Special function folder E2 in NumPy: gamma from scipy.special (NumPy has none), on the host."""

import numpy as np
import scipy.special
from kbench import setup


def gamma(x: np.ndarray) -> np.ndarray:
    return scipy.special.gamma(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(gamma)(x))
