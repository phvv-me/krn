"""KernelBench level 1, problem 43 in krn: 3D max pooling over each (batch, channel) volume, one item per output
element. Each item takes the maximum of its dilated window in three loops, and skips the taps that fall in the
padding."""

import numpy as np
from kbench import setup

import krn
from krn import T, Tensor, items, kernel, math

KERNEL, STRIDE, PADDING, DILATION = 3, 2, 1, 3


@kernel
def max_pool3d(
    x: Tensor[T.f32, T.L[4]],
    y: Tensor[T.f32, T.L[4]],
    kernel_size: T.i64,
    stride: T.i64,
    padding: T.i64,
    dilation: T.i64,
) -> None:
    for n, a, b, c in items(y.shape[0], y.shape[1], y.shape[2], y.shape[3]):
        best = T.f32(-math.inf)
        for u in range(kernel_size):
            for v in range(kernel_size):
                for w in range(kernel_size):
                    i = a * stride - padding + u * dilation
                    j = b * stride - padding + v * dilation
                    k = c * stride - padding + w * dilation
                    if i >= 0 and i < x.shape[1] and j >= 0 and j < x.shape[2] and k >= 0 and k < x.shape[3]:
                        best = max(best, x[n, i, j, k])
        y[n, a, b, c] = best


@setup
def check(data, bench, device):
    (x,) = data.inputs
    volumes = np.ascontiguousarray(x.reshape(-1, *x.shape[2:]))
    span = DILATION * (KERNEL - 1) + 1
    out = [(size + 2 * PADDING - span) // STRIDE + 1 for size in x.shape[2:]]
    y = krn.empty((volumes.shape[0], *out), dtype=T.f32, device=device)
    bench(max_pool3d)(
        krn.tensor(volumes, device=device), y, T.i64(KERNEL), T.i64(STRIDE), T.i64(PADDING), T.i64(DILATION)
    )
    data.check(y.numpy().reshape(x.shape[0], x.shape[1], *out))
