"""KernelBench level 1, problem 38 in NumPy: L1 normalization over dimension 1, in float32."""

import numpy as np
from kbench import setup


def l1_norm(x: np.ndarray) -> np.ndarray:
    return x / np.mean(np.abs(x), axis=1, keepdims=True)


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(l1_norm)(x))
