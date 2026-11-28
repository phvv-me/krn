"""KernelBench level 1, problem 72: a 3D transposed convolution with stride 2, padding (1, 2, 3), output padding 1,
4 groups and dilation 1, in float64."""

import itertools

import numpy as np

STRIDE, PADDING, OUTPUT_PADDING, DILATION, GROUPS = (2, 2, 2), (1, 2, 3), (1, 1, 1), (1, 1, 1), 4


def reference(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Each input voxel scattered onto the strided, dilated positions of every kernel tap, in float64 on a canvas with
    no padding. The padding is then cropped from the near end, and the output padding extends the far end."""
    v, kernel = x.astype(np.float64), w.astype(np.float64)
    in_per_group, out_per_group = v.shape[1] // GROUPS, kernel.shape[1]
    sizes, taps = v.shape[2:], kernel.shape[2:]
    spans = [(size - 1) * st + dl * (k - 1) + 1 for size, st, dl, k in zip(sizes, STRIDE, DILATION, taps, strict=True)]
    extents = [span + op for span, op in zip(spans, OUTPUT_PADDING, strict=True)]
    canvas = np.zeros((v.shape[0], out_per_group * GROUPS, *extents))
    for tap in itertools.product(*(range(k) for k in taps)):
        window = tuple(
            slice(t * dl, t * dl + (size - 1) * st + 1, st)
            for t, dl, size, st in zip(tap, DILATION, sizes, STRIDE, strict=True)
        )
        for g in range(GROUPS):
            channels = slice(g * in_per_group, (g + 1) * in_per_group)
            outs = slice(g * out_per_group, (g + 1) * out_per_group)
            contribution = np.einsum("nixyz,io->noxyz", v[:, channels], kernel[channels, :, *tap], optimize=True)
            canvas[(slice(None), outs, *window)] += contribution
    crop = tuple(slice(p, p + span - 2 * p + op) for p, span, op in zip(PADDING, spans, OUTPUT_PADDING, strict=True))
    return canvas[(slice(None), slice(None), *crop)]
