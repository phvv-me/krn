"""KernelBench level 1, problem 74: a 1D transposed convolution with dilation 3, stride 1, no padding, one group, in
float64."""

import numpy as np

STRIDE, PADDING, OUTPUT_PADDING, DILATION, GROUPS = 1, 0, 0, 3, 1


def reference(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Each input sample scattered onto the strided, dilated span of every kernel tap, in float64 on a canvas with no
    padding. The padding is then cropped from the near end, and the output padding extends the far end."""
    v, kernel = x.astype(np.float64), w.astype(np.float64)
    in_per_group, out_per_group = v.shape[1] // GROUPS, kernel.shape[1]
    length, k = v.shape[2], kernel.shape[2]
    span = (length - 1) * STRIDE + DILATION * (k - 1) + 1
    canvas = np.zeros((v.shape[0], out_per_group * GROUPS, span + OUTPUT_PADDING))
    for a in range(k):
        window = slice(a * DILATION, a * DILATION + (length - 1) * STRIDE + 1, STRIDE)
        for g in range(GROUPS):
            channels = slice(g * in_per_group, (g + 1) * in_per_group)
            outs = slice(g * out_per_group, (g + 1) * out_per_group)
            canvas[:, outs, window] += np.einsum("nil,io->nol", v[:, channels], kernel[channels, :, a], optimize=True)
    return canvas[:, :, PADDING : PADDING + span - 2 * PADDING + OUTPUT_PADDING]
