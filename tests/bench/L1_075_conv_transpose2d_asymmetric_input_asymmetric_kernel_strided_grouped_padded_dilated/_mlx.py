"""KernelBench level 1, problem 75 in MLX: a 2D transposed convolution, stride (2, 3), padding (1, 2), dilation (2, 1),
4 groups, `mx.conv_transpose2d` in MLX's channels-last layout. The input and weight are laid out channels-last once
outside the timed call, and the output is read back channels-first for the check."""

import mlx.core as mx
import numpy as np
from kbench import setup

STRIDE, PADDING, OUTPUT_PADDING, DILATION, GROUPS = (2, 3), (1, 2), 0, (2, 1), 4


def _weight(w: np.ndarray) -> np.ndarray:
    """torch's transposed weight (in, out / groups, *kernel) as MLX's (out, *kernel, in / groups), group by group."""
    cin, per_group, *kernel = w.shape
    grouped = np.moveaxis(w.reshape(GROUPS, cin // GROUPS, per_group, *kernel), 1, -1)
    return grouped.reshape(GROUPS * per_group, *kernel, cin // GROUPS)


def conv_transpose2d(x: mx.array, w: mx.array) -> mx.array:
    out = mx.conv_transpose2d(
        x, w, stride=STRIDE, padding=PADDING, dilation=DILATION, output_padding=OUTPUT_PADDING, groups=GROUPS
    )
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    x, w = data.inputs
    out = bench(conv_transpose2d)(mx.array(np.moveaxis(x, 1, -1)), mx.array(_weight(w)))
    data.check(np.moveaxis(np.array(out), -1, 1))
