"""KernelBench level 1, problem 57 in NumPy: the 2D transposed convolution, scattering each kernel position, float32."""

import numpy as np
from kbench import setup


def conv_transpose2d(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    n, _, h, width = x.shape
    kh, kw = w.shape[2], w.shape[3]
    out = np.zeros((n, w.shape[1], h + kh - 1, width + kw - 1), np.float32)
    for u in range(kh):
        for k in range(kw):
            out[:, :, u : u + h, k : k + width] += np.einsum("nixy,io->noxy", x, w[:, :, u, k])
    return out


@setup
def check(data, bench):
    x, w = data.inputs
    data.check(bench(conv_transpose2d)(x, w))
