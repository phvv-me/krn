"""KernelBench level 1, problem 65: a 2D transposed convolution, asymmetric kernel, stride 1, no padding, in float64."""

import numpy as np


def reference(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Each input element scattered over the output window of every kernel position, accumulated in float64."""
    v, kernel = x.astype(np.float64), w.astype(np.float64)
    n, _, h, width = v.shape
    kh, kw = kernel.shape[2], kernel.shape[3]
    out = np.zeros((n, kernel.shape[1], h + kh - 1, width + kw - 1))
    for u in range(kh):
        for k in range(kw):
            out[:, :, u : u + h, k : k + width] += np.einsum("nixy,io->noxy", v, kernel[:, :, u, k], optimize=True)
    return out
