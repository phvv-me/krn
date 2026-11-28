"""KernelBench level 1, problem 63: a 2D convolution, stride 1, no padding, one group, computed in float64."""

import numpy as np


def reference(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Cross-correlation of each image with each filter over its channels, accumulated in float64: the valid windows of
    the input against the weights, summed over channels and kernel positions.

    One product over channels per kernel tap, summed over the taps: each is a BLAS matmul, where one einsum over the
    strided windows ran unblocked and took minutes at kb (2026-11-24)."""
    x, w = x.astype(np.float64), w.astype(np.float64)
    (kh, kw), (oh, ow) = w.shape[2:], (x.shape[2] - w.shape[2] + 1, x.shape[3] - w.shape[3] + 1)
    out = np.zeros((x.shape[0], w.shape[0], oh, ow))
    for i in range(kh):
        for j in range(kw):
            out += np.einsum("ncxy,oc->noxy", x[:, :, i : i + oh, j : j + ow], w[:, :, i, j], optimize=True)
    return out
