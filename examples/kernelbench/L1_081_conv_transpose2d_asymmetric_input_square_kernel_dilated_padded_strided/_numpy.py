"""KernelBench level 1, problem 81 in NumPy: the 2D transposed convolution with stride, padding and dilation, scattering
each kernel tap onto a float32 canvas."""

import itertools

import numpy as np
from kbench import setup

STRIDE, PADDING, DILATION, GROUPS = (5, 5), (1, 1), (2, 2), 1


def conv_transpose2d(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    sizes, taps = x.shape[2:], w.shape[2:]
    spans = [(size - 1) * st + dl * (k - 1) + 1 for size, st, dl, k in zip(sizes, STRIDE, DILATION, taps, strict=True)]
    canvas = np.zeros((x.shape[0], w.shape[1], *spans), np.float32)
    for tap in itertools.product(*(range(k) for k in taps)):
        window = tuple(
            slice(t * dl, t * dl + (size - 1) * st + 1, st)
            for t, dl, size, st in zip(tap, DILATION, sizes, STRIDE, strict=True)
        )
        canvas[(slice(None), slice(None), *window)] += np.einsum("nixy,io->noxy", x, w[:, :, *tap])
    crop = tuple(slice(p, span - p) for p, span in zip(PADDING, spans, strict=True))
    return canvas[(slice(None), slice(None), *crop)]


@setup
def check(data, bench):
    x, w = data.inputs
    data.check(bench(conv_transpose2d)(x, w))
