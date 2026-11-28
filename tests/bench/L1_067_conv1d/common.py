"""KernelBench level 1, problem 67: a 1D convolution with stride 1, no padding, one group and dilation 1, in float64."""

import numpy as np

STRIDE, PADDING, DILATION, GROUPS = 1, 0, 1, 1


def reference(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Each output is the sum over every kernel tap of the input sample at its strided, dilated position, in float64.
    The output has floor((length + 2 * padding - dilation * (kernel - 1) - 1) / stride) + 1 samples."""
    v, kernel = x.astype(np.float64), w.astype(np.float64)
    padded = np.pad(v, ((0, 0), (0, 0), (PADDING, PADDING)))
    in_per_group, out_per_group, k = kernel.shape[1], kernel.shape[0] // GROUPS, kernel.shape[2]
    out_len = (v.shape[2] + 2 * PADDING - DILATION * (k - 1) - 1) // STRIDE + 1
    out = np.zeros((v.shape[0], kernel.shape[0], out_len))
    for a in range(k):
        window = slice(a * DILATION, a * DILATION + (out_len - 1) * STRIDE + 1, STRIDE)
        for g in range(GROUPS):
            channels = slice(g * in_per_group, (g + 1) * in_per_group)
            outs = slice(g * out_per_group, (g + 1) * out_per_group)
            out[:, outs] += np.einsum("nil,oi->nol", padded[:, channels, window], kernel[outs, :, a])
    return out
