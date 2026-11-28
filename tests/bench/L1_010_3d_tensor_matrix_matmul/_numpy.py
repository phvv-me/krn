"""KernelBench level 1, problem 10 in NumPy: `np.matmul` of a 3D tensor with a matrix, in float32, on the host."""

import numpy as np
from kbench import setup


@setup
def check(data, bench):
    a, b = data.inputs
    data.check(bench(np.matmul)(a, b))
