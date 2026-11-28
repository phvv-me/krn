"""KernelBench level 1, problem 44 in MLX: 1D average pooling, kernel 8, stride 1, padding 4, the zero padding counted
as torch's default does: the kernel's slices of the zero-padded input summed in one compiled sum, over 8."""

import mlx.core as mx
import numpy as np
from kbench import setup

KERNEL, STRIDE, PADDING = 8, 1, 4


@mx.compile
def _pooled(x: mx.array) -> mx.array:
    padded = mx.pad(x, ((0, 0), (0, 0), (PADDING, PADDING)))
    span = STRIDE * ((x.shape[2] + 2 * PADDING - KERNEL) // STRIDE)
    total = padded[:, :, 0 : span + 1 : STRIDE]
    for k in range(1, KERNEL):
        total = total + padded[:, :, k : k + span + 1 : STRIDE]
    return total / KERNEL


def avg_pool1d(x: mx.array) -> mx.array:
    out = _pooled(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(avg_pool1d)(mx.array(x))))
