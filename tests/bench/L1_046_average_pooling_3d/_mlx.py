"""KernelBench level 1, problem 46 in MLX: 3D average pooling, kernel 3, stride 2, padding 1, the zero padding counted
as torch's default does: the 27 strided slices of the zero-padded input summed in one compiled sum, over 27."""

import mlx.core as mx
import numpy as np
from kbench import setup

KERNEL, STRIDE, PADDING = 3, 2, 1


@mx.compile
def _pooled(x: mx.array) -> mx.array:
    padded = mx.pad(x, ((0, 0), (0, 0), (PADDING, PADDING), (PADDING, PADDING), (PADDING, PADDING)))
    spans = [STRIDE * ((size + 2 * PADDING - KERNEL) // STRIDE) for size in x.shape[2:]]
    total = None
    for i in range(KERNEL):
        for j in range(KERNEL):
            for k in range(KERNEL):
                window = padded[
                    :, :, i : i + spans[0] + 1 : STRIDE, j : j + spans[1] + 1 : STRIDE, k : k + spans[2] + 1 : STRIDE
                ]
                total = window if total is None else total + window
    return total / KERNEL**3


def avg_pool3d(x: mx.array) -> mx.array:
    out = _pooled(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(avg_pool3d)(mx.array(x))))
