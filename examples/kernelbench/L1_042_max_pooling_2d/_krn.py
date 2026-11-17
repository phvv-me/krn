"""KernelBench level 1, problem 42 in krn: 2D max pooling over each (batch, channel) plane, one item per output element.
Each item takes the maximum of its dilated window in two loops, and skips the taps that fall in the padding."""

import numpy as np
from kbench import setup

import krn
from krn import T, Tensor, items, kernel, math

KERNEL, STRIDE, PADDING, DILATION = 4, 1, 1, 1


@kernel
def max_pool2d(
    x: Tensor[T.f32, T.L[3]],
    y: Tensor[T.f32, T.L[3]],
    kernel_size: T.i64,
    stride: T.i64,
    padding: T.i64,
    dilation: T.i64,
) -> None:
    for n, r, c in items(y.shape[0], y.shape[1], y.shape[2]):
        best = T.f32(-math.inf)
        for u in range(kernel_size):
            for v in range(kernel_size):
                i = r * stride - padding + u * dilation
                j = c * stride - padding + v * dilation
                if i >= 0 and i < x.shape[1] and j >= 0 and j < x.shape[2]:
                    best = max(best, x[n, i, j])
        y[n, r, c] = best


@setup
def check(data, bench, device):
    (x,) = data.inputs
    planes = np.ascontiguousarray(x.reshape(-1, x.shape[2], x.shape[3]))
    span = DILATION * (KERNEL - 1) + 1
    out_height = (x.shape[2] + 2 * PADDING - span) // STRIDE + 1
    out_width = (x.shape[3] + 2 * PADDING - span) // STRIDE + 1
    y = krn.empty((planes.shape[0], out_height, out_width), dtype=T.f32, device=device)
    bench(max_pool2d)(
        krn.tensor(planes, device=device), y, T.i64(KERNEL), T.i64(STRIDE), T.i64(PADDING), T.i64(DILATION)
    )
    data.check(y.numpy().reshape(x.shape[0], x.shape[1], out_height, out_width))
