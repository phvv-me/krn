"""KernelBench level 1, problem 27 in NumPy: SELU, in float32."""

import numpy as np
from kbench import setup


def selu(x: np.ndarray) -> np.ndarray:
    lift = np.float32(1.6732632423543772) * (np.exp(x) - np.float32(1))
    return np.float32(1.0507009873554805) * np.where(x > 0, x, lift)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(selu)(x))
