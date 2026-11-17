"""KernelBench level 1, problem 79 in NumPy: the 1D transposed convolution with stride, padding and dilation, scattering
each kernel tap onto a float32 canvas."""

import numpy as np
from kbench import setup

STRIDE, PADDING, OUTPUT_PADDING, DILATION, GROUPS = 2, 1, 0, 2, 1


def conv_transpose1d(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    in_per_group, out_per_group = x.shape[1] // GROUPS, w.shape[1]
    length, k = x.shape[2], w.shape[2]
    span = (length - 1) * STRIDE + DILATION * (k - 1) + 1
    out = np.zeros((x.shape[0], out_per_group * GROUPS, span + OUTPUT_PADDING), np.float32)
    for a in range(k):
        window = slice(a * DILATION, a * DILATION + (length - 1) * STRIDE + 1, STRIDE)
        for g in range(GROUPS):
            channels = slice(g * in_per_group, (g + 1) * in_per_group)
            outs = slice(g * out_per_group, (g + 1) * out_per_group)
            out[:, outs, window] += np.einsum("nil,io->nol", x[:, channels], w[channels, :, a])
    return out[:, :, PADDING : PADDING + span - 2 * PADDING + OUTPUT_PADDING]


@setup
def check(data, bench):
    x, w = data.inputs
    data.check(bench(conv_transpose1d)(x, w))
