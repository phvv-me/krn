"""KernelBench level 1, problem 72 in NumPy: the 3D transposed convolution with stride, padding, output padding and
groups, scattering each kernel tap onto a float32 canvas."""

import itertools

import numpy as np
from kbench import setup

STRIDE, PADDING, OUTPUT_PADDING, DILATION, GROUPS = (2, 2, 2), (1, 2, 3), (1, 1, 1), (1, 1, 1), 4


def conv_transpose3d(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    in_per_group, out_per_group = x.shape[1] // GROUPS, w.shape[1]
    sizes, taps = x.shape[2:], w.shape[2:]
    spans = [(size - 1) * st + dl * (k - 1) + 1 for size, st, dl, k in zip(sizes, STRIDE, DILATION, taps, strict=True)]
    extents = [span + op for span, op in zip(spans, OUTPUT_PADDING, strict=True)]
    canvas = np.zeros((x.shape[0], out_per_group * GROUPS, *extents), np.float32)
    for tap in itertools.product(*(range(k) for k in taps)):
        window = tuple(
            slice(t * dl, t * dl + (size - 1) * st + 1, st)
            for t, dl, size, st in zip(tap, DILATION, sizes, STRIDE, strict=True)
        )
        for g in range(GROUPS):
            channels = slice(g * in_per_group, (g + 1) * in_per_group)
            outs = slice(g * out_per_group, (g + 1) * out_per_group)
            canvas[(slice(None), outs, *window)] += np.einsum("nixyz,io->noxyz", x[:, channels], w[channels, :, *tap])
    crop = tuple(slice(p, p + span - 2 * p + op) for p, span, op in zip(PADDING, spans, OUTPUT_PADDING, strict=True))
    return canvas[(slice(None), slice(None), *crop)]


@setup
def check(data, bench):
    x, w = data.inputs
    data.check(bench(conv_transpose3d)(x, w))
