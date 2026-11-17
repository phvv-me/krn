"""Special function folder E2 in NumPy: ndtr from scipy.special (NumPy has none), on the host."""

import numpy as np
import scipy.special
from kbench import setup


def ndtr(x: np.ndarray) -> np.ndarray:
    return scipy.special.ndtr(x)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(ndtr)(x))
