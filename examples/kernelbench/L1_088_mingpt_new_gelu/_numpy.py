"""KernelBench level 1, problem 88 in NumPy: MinGPT's tanh GELU in float32, on the host."""

import numpy as np
from kbench import setup


def new_gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(new_gelu)(x))
