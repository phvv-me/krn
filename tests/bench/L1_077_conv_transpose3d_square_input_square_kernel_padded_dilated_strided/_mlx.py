"""KernelBench level 1, problem 77 in MLX: a 3D transposed convolution, stride 2, padding 1, dilation 2,
`mx.conv_transpose3d` in MLX's channels-last layout. The input and weight are laid out channels-last once outside the
timed call, and the output is read back channels-first for the check."""

import mlx.core as mx
import numpy as np
from kbench import setup

STRIDE, PADDING, OUTPUT_PADDING, DILATION = (2, 2, 2), (1, 1, 1), 0, (2, 2, 2)


def _weight(w: np.ndarray) -> np.ndarray:
    """torch's transposed weight (in, out, *kernel) as MLX's (out, *kernel, in)."""
    return np.moveaxis(w, 0, -1)


def conv_transpose3d(x: mx.array, w: mx.array) -> mx.array:
    out = mx.conv_transpose3d(x, w, stride=STRIDE, padding=PADDING, dilation=DILATION, output_padding=OUTPUT_PADDING)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    x, w = data.inputs
    out = bench(conv_transpose3d)(mx.array(np.moveaxis(x, 1, -1)), mx.array(_weight(w)))
    data.check(np.moveaxis(np.array(out), -1, 1))
