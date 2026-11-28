"""KernelBench level 1, problem 54: a 3D convolution with stride 1, no padding, one group and dilation 1, in float64."""

import itertools

import numpy as np

STRIDE, PADDING, DILATION, GROUPS = (1, 1, 1), (0, 0, 0), (1, 1, 1), 1


def reference(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Each output voxel sums, over every kernel tap, the input voxel at its strided, dilated position, in float64. The
    output extent per axis is floor((size + 2 * padding - dilation * (kernel - 1) - 1) / stride) + 1."""
    v, kernel = x.astype(np.float64), w.astype(np.float64)
    padded = np.pad(v, ((0, 0), (0, 0), *((p, p) for p in PADDING)))
    in_per_group, out_per_group = kernel.shape[1], kernel.shape[0] // GROUPS
    taps = kernel.shape[2:]
    out_sizes = [
        (size + 2 * p - dl * (k - 1) - 1) // st + 1
        for size, p, dl, k, st in zip(v.shape[2:], PADDING, DILATION, taps, STRIDE, strict=True)
    ]
    out = np.zeros((v.shape[0], kernel.shape[0], *out_sizes))
    for tap in itertools.product(*(range(k) for k in taps)):
        window = tuple(
            slice(t * dl, t * dl + (osz - 1) * st + 1, st)
            for t, dl, osz, st in zip(tap, DILATION, out_sizes, STRIDE, strict=True)
        )
        for g in range(GROUPS):
            channels = slice(g * in_per_group, (g + 1) * in_per_group)
            outs = slice(g * out_per_group, (g + 1) * out_per_group)
            patch = padded[(slice(None), channels, *window)]
            out[:, outs] += np.einsum("nixyz,oi->noxyz", patch, kernel[outs, :, *tap], optimize=True)
    return out
