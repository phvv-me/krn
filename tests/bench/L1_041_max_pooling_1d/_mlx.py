"""KernelBench level 1, problem 41 in MLX: 1D max pooling, kernel 8, stride 1, padding 4, dilation 3. `mlx.nn` pooling
takes no dilation, so the input is padded with -inf and the kernel's strided slices meet in one compiled maximum."""

import mlx.core as mx
import numpy as np
from kbench import setup

KERNEL, STRIDE, PADDING, DILATION = 8, 1, 4, 3


@mx.compile
def _pooled(x: mx.array) -> mx.array:
    padded = mx.pad(x, ((0, 0), (0, 0), (PADDING, PADDING)), constant_values=float("-inf"))
    span = STRIDE * ((x.shape[2] + 2 * PADDING - DILATION * (KERNEL - 1) - 1) // STRIDE)
    out = padded[:, :, 0 : span + 1 : STRIDE]
    for k in range(1, KERNEL):
        out = mx.maximum(out, padded[:, :, k * DILATION : k * DILATION + span + 1 : STRIDE])
    return out


def max_pool1d(x: mx.array) -> mx.array:
    out = _pooled(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(np.array(bench(max_pool1d)(mx.array(x))))
