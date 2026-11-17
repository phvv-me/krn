"""KernelBench level 1, problem 7 in NumPy: `np.matmul` of two float32 matrices with a small inner dimension,
on the host."""

import numpy as np
from kbench import setup


@setup
def check(data, bench):
    a, b = data.inputs
    data.check(bench(np.matmul)(a, b))
