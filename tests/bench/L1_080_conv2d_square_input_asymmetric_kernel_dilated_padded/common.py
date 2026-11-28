"""KernelBench level 1, problem 80: a 2D convolution with stride 1, padding (2, 4), dilation (2, 3) and one group, in
float64."""

import numpy as np

STRIDE, PADDING, DILATION, GROUPS = (1, 1), (2, 4), (2, 3), 1


def reference(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Cross-correlation of each zero-padded image with each filter, every kernel tap sampled at its dilated offset and
    at every stride-th window, in float64: one einsum over the channels for each tap."""
    padded = np.pad(x.astype(np.float64), ((0, 0), (0, 0), (PADDING[0],) * 2, (PADDING[1],) * 2))
    kernel = w.astype(np.float64)
    out_h, out_w = (
        (size + 2 * pad - dil * (k - 1) - 1) // st + 1
        for size, pad, dil, k, st in zip(x.shape[2:], PADDING, DILATION, kernel.shape[2:], STRIDE, strict=True)
    )
    out = np.zeros((x.shape[0], kernel.shape[0], out_h, out_w))
    for u in range(kernel.shape[2]):
        for v in range(kernel.shape[3]):
            rows = slice(u * DILATION[0], u * DILATION[0] + STRIDE[0] * (out_h - 1) + 1, STRIDE[0])
            cols = slice(v * DILATION[1], v * DILATION[1] + STRIDE[1] * (out_w - 1) + 1, STRIDE[1])
            out += np.einsum("nixy,oi->noxy", padded[:, :, rows, cols], kernel[:, :, u, v], optimize=True)
    return out
