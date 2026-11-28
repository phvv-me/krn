"""KernelBench level 1, problem 3 in NumPy: `np.matmul` over a batch of float32 matrix pairs, on the host."""

import numpy as np
from kbench import setup


@setup
def check(data, bench):
    a, b = data.inputs
    data.check(bench(np.matmul)(a, b))
