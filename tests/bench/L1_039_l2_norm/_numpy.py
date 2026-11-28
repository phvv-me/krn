"""KernelBench level 1, problem 39 in NumPy: L2 normalization over dimension 1, in float32."""

import numpy as np
from kbench import setup


def l2_norm(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt(np.sum(x * x, axis=1, keepdims=True))


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(l2_norm)(x))
