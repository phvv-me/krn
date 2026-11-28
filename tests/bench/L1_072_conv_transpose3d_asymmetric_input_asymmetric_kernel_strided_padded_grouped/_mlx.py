"""KernelBench level 1, problem 72 in MLX: a 3D transposed convolution, stride 2, padding (1, 2, 3), output padding 1, 4
groups, `mx.conv_transpose3d` in MLX's channels-last layout. MLX takes groups in 1D and 2D convolutions only, so each
group is its own transposed convolution. The input and weight are laid out channels-last once outside the timed call,
and the output is read back channels-first for the check."""

import mlx.core as mx
import numpy as np
from kbench import setup

STRIDE, PADDING, OUTPUT_PADDING, DILATION, GROUPS = (2, 2, 2), (1, 2, 3), (1, 1, 1), 1, 4


def _weight(w: np.ndarray) -> np.ndarray:
    """torch's transposed weight (in, out / groups, *kernel) as MLX's (out, *kernel, in / groups), group by group."""
    cin, per_group, *kernel = w.shape
    grouped = np.moveaxis(w.reshape(GROUPS, cin // GROUPS, per_group, *kernel), 1, -1)
    return grouped.reshape(GROUPS * per_group, *kernel, cin // GROUPS)


def conv_transpose3d(x: mx.array, w: mx.array) -> mx.array:
    inputs, outputs = x.shape[-1] // GROUPS, w.shape[0] // GROUPS
    parts = [
        mx.conv_transpose3d(
            x[..., g * inputs : (g + 1) * inputs],
            w[g * outputs : (g + 1) * outputs],
            stride=STRIDE,
            padding=PADDING,
            dilation=DILATION,
            output_padding=OUTPUT_PADDING,
        )
        for g in range(GROUPS)
    ]
    out = mx.concatenate(parts, axis=-1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    x, w = data.inputs
    out = bench(conv_transpose3d)(mx.array(np.moveaxis(x, 1, -1)), mx.array(_weight(w)))
    data.check(np.moveaxis(np.array(out), -1, 1))
