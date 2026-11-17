"""KernelBench level 1, problem 9 in NumPy: `np.matmul` of a tall and skinny pair of float32 matrices, on the host."""

import numpy as np
from kbench import setup


@setup
def check(data, bench):
    a, b = data.inputs
    data.check(bench(np.matmul)(a, b))
