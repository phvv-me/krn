"""KernelBench level 1, problem 57: a 2D transposed convolution, stride 1, no padding, in float64."""

import numpy as np


def reference(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Each input element scattered over the output window of every kernel position, accumulated in float64. The
    weights are (in, out, kernel_h, kernel_w); the output is the full (height + kernel_h - 1) by
    (width + kernel_w - 1) plane."""
    v, kernel = x.astype(np.float64), w.astype(np.float64)
    n, _, h, width = v.shape
    kh, kw = kernel.shape[2], kernel.shape[3]
    out = np.zeros((n, kernel.shape[1], h + kh - 1, width + kw - 1))
    for u in range(kh):
        for k in range(kw):
            out[:, :, u : u + h, k : k + width] += np.einsum("nixy,io->noxy", v, kernel[:, :, u, k], optimize=True)
    return out
