"""KernelBench level 1, problem 80 in NumPy: the 2D cross-correlation with stride, padding and dilation, one tap at a
time, in float32."""

import numpy as np
from kbench import setup

STRIDE, PADDING, DILATION, GROUPS = (1, 1), (2, 4), (2, 3), 1


def conv2d(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    padded = np.pad(x, ((0, 0), (0, 0), (PADDING[0],) * 2, (PADDING[1],) * 2))
    out_h, out_w = (
        (size + 2 * pad - dil * (k - 1) - 1) // st + 1
        for size, pad, dil, k, st in zip(x.shape[2:], PADDING, DILATION, w.shape[2:], STRIDE, strict=True)
    )
    out = np.zeros((x.shape[0], w.shape[0], out_h, out_w), np.float32)
    for u in range(w.shape[2]):
        for v in range(w.shape[3]):
            rows = slice(u * DILATION[0], u * DILATION[0] + STRIDE[0] * (out_h - 1) + 1, STRIDE[0])
            cols = slice(v * DILATION[1], v * DILATION[1] + STRIDE[1] * (out_w - 1) + 1, STRIDE[1])
            out += np.einsum("nixy,oi->noxy", padded[:, :, rows, cols], w[:, :, u, v])
    return out


@setup
def check(data, bench):
    x, w = data.inputs
    data.check(bench(conv2d)(x, w))
