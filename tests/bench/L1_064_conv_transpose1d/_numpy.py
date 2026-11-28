"""KernelBench level 1, problem 64 in NumPy: the 1D transposed convolution, scattering each kernel position."""

import numpy as np
from kbench import setup


def conv_transpose1d(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    n, _, length = x.shape
    k = w.shape[2]
    out = np.zeros((n, w.shape[1], length + k - 1), np.float32)
    for a in range(k):
        out[:, :, a : a + length] += np.einsum("nil,io->nol", x, w[:, :, a])
    return out


@setup
def check(data, bench):
    x, w = data.inputs
    data.check(bench(conv_transpose1d)(x, w))
