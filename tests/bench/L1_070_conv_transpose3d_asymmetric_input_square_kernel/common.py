"""KernelBench level 1, problem 70: a 3D transposed convolution, stride 1, no padding, one group, in float64."""

import numpy as np


def reference(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Each input voxel scattered over the output box of every kernel position, in float64. The output is the full
    (depth + kernel_d - 1) by (height + kernel_h - 1) by (width + kernel_w - 1) volume."""
    v, kernel = x.astype(np.float64), w.astype(np.float64)
    n, _, d, h, width = v.shape
    kd, kh, kw = kernel.shape[2], kernel.shape[3], kernel.shape[4]
    out = np.zeros((n, kernel.shape[1], d + kd - 1, h + kh - 1, width + kw - 1))
    for a in range(kd):
        for u in range(kh):
            for k in range(kw):
                out[:, :, a : a + d, u : u + h, k : k + width] += np.einsum(
                    "nixyz,io->noxyz", v, kernel[:, :, a, u, k], optimize=True
                )
    return out
