"""KernelBench level 1, problem 68 in NumPy: the 3D transposed convolution, scattering each kernel position."""

import numpy as np
from kbench import setup


def conv_transpose3d(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    n, _, d, h, width = x.shape
    kd, kh, kw = w.shape[2], w.shape[3], w.shape[4]
    out = np.zeros((n, w.shape[1], d + kd - 1, h + kh - 1, width + kw - 1), np.float32)
    for a in range(kd):
        for u in range(kh):
            for k in range(kw):
                out[:, :, a : a + d, u : u + h, k : k + width] += np.einsum("nixyz,io->noxyz", x, w[:, :, a, u, k])
    return out


@setup
def check(data, bench):
    x, w = data.inputs
    data.check(bench(conv_transpose3d)(x, w))
