"""KernelBench level 1, problem 64: a 1D transposed convolution, stride 1, no padding, one group, in float64."""

import numpy as np


def reference(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Each input sample scattered over the output span of every kernel position, in float64. The output is the full
    (length + kernel - 1) span."""
    v, kernel = x.astype(np.float64), w.astype(np.float64)
    n, _, length = v.shape
    k = kernel.shape[2]
    out = np.zeros((n, kernel.shape[1], length + k - 1))
    for a in range(k):
        out[:, :, a : a + length] += np.einsum("nil,io->nol", v, kernel[:, :, a], optimize=True)
    return out
