"""KernelBench level 1, problem 45 in MLX: 2D average pooling, kernel 11, stride 11: the windows do not overlap, so the
input cropped to whole windows is reshaped into them and each is averaged."""

import mlx.core as mx
import numpy as np
from kbench import setup

KERNEL = 11


def avg_pool2d(x: mx.array) -> mx.array:
    batch, channels, height, width = x.shape
    rows, cols = height // KERNEL, width // KERNEL
    windows = x[:, :, : rows * KERNEL, : cols * KERNEL].reshape(batch, channels, rows, KERNEL, cols, KERNEL)
    out = mx.mean(windows, axis=(3, 5))
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(avg_pool2d)(mx.array(x))))
