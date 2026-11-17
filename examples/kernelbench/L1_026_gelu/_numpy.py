"""KernelBench level 1, problem 26 in NumPy: the exact GELU with SciPy's float32 erf, on the host."""

import numpy as np
from kbench import setup
from scipy.special import erf


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + erf(x * 0.7071067811865476))


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(gelu)(x))
