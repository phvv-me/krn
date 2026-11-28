"""KernelBench level 1, problem 36 in NumPy: RMS normalization over the feature axis, in float32."""

import numpy as np
from kbench import setup


def rms_norm(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + np.float32(1e-5))


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(rms_norm)(x))
