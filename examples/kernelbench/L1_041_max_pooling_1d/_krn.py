"""KernelBench level 1, problem 41 in krn: 1D max pooling, one item per output element. Each item takes the maximum of
its dilated window in a loop, and skips the taps that fall in the padding, which never win a maximum."""

import numpy as np
from kbench import setup

import krn
from krn import Matrix, T, items, kernel, math

KERNEL, STRIDE, PADDING, DILATION = 8, 1, 4, 3


@kernel
def max_pool1d(
    x: Matrix[T.f32], y: Matrix[T.f32], kernel_size: T.i64, stride: T.i64, padding: T.i64, dilation: T.i64
) -> None:
    for r, o in items(y.shape[0], y.shape[1]):
        best = T.f32(-math.inf)
        for t in range(kernel_size):
            i = o * stride - padding + t * dilation
            if i >= 0 and i < x.shape[1]:
                best = max(best, x[r, i])
        y[r, o] = best


@setup
def check(data, bench, device):
    (x,) = data.inputs
    rows = np.ascontiguousarray(x.reshape(-1, x.shape[2]))
    span = DILATION * (KERNEL - 1) + 1
    out_length = (x.shape[2] + 2 * PADDING - span) // STRIDE + 1
    y = krn.empty((rows.shape[0], out_length), dtype=T.f32, device=device)
    bench(max_pool1d)(krn.tensor(rows, device=device), y, T.i64(KERNEL), T.i64(STRIDE), T.i64(PADDING), T.i64(DILATION))
    data.check(y.numpy().reshape(x.shape[0], x.shape[1], out_length))
