"""KernelBench level 1, problem 32 in NumPy: HardTanh, in float32."""

import numpy as np
from kbench import setup


def hardtanh(x: np.ndarray) -> np.ndarray:
    return np.clip(x, np.float32(-1), np.float32(1))


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(hardtanh)(x))
