"""KernelBench level 1, problem 81: a 2D transposed convolution with stride 5, padding 1, dilation 2 and one group, in
float64."""

import itertools

import numpy as np

STRIDE, PADDING, DILATION, GROUPS = (5, 5), (1, 1), (2, 2), 1


def reference(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Each input pixel scattered onto the strided, dilated positions of every kernel tap, in float64 on a canvas with
    no padding. The padding is then cropped from both ends."""
    v, kernel = x.astype(np.float64), w.astype(np.float64)
    sizes, taps = v.shape[2:], kernel.shape[2:]
    spans = [(size - 1) * st + dl * (k - 1) + 1 for size, st, dl, k in zip(sizes, STRIDE, DILATION, taps, strict=True)]
    canvas = np.zeros((v.shape[0], kernel.shape[1], *spans))
    for tap in itertools.product(*(range(k) for k in taps)):
        window = tuple(
            slice(t * dl, t * dl + (size - 1) * st + 1, st)
            for t, dl, size, st in zip(tap, DILATION, sizes, STRIDE, strict=True)
        )
        canvas[(slice(None), slice(None), *window)] += np.einsum("nixy,io->noxy", v, kernel[:, :, *tap], optimize=True)
    crop = tuple(slice(p, span - p) for p, span in zip(PADDING, spans, strict=True))
    return canvas[(slice(None), slice(None), *crop)]
