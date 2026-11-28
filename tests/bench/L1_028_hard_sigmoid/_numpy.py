"""KernelBench level 1, problem 28 in NumPy: HardSigmoid, in float32."""

import numpy as np
from kbench import setup


def hard_sigmoid(x: np.ndarray) -> np.ndarray:
    return np.minimum(np.maximum(x / np.float32(6) + np.float32(0.5), np.float32(0)), np.float32(1))


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(hard_sigmoid)(x))
