"""KernelBench level 1, problem 44 in krn: 1D average pooling, one item per output element. Each item sums the taps of
its window that fall in the input, in a loop, and divides by the kernel size: the padded taps are zeros, so they add
nothing."""

import numpy as np
from kbench import setup

import krn
from krn import Matrix, T, items, kernel

KERNEL, STRIDE, PADDING = 8, 1, 4


@kernel
def avg_pool1d(x: Matrix[T.f32], y: Matrix[T.f32], kernel_size: T.i64, stride: T.i64, padding: T.i64) -> None:
    for r, o in items(y.shape[0], y.shape[1]):
        total = T.f32(0)
        for t in range(kernel_size):
            i = o * stride - padding + t
            if i >= 0 and i < x.shape[1]:
                total += x[r, i]
        y[r, o] = total / T.f32(kernel_size)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    rows = np.ascontiguousarray(x.reshape(-1, x.shape[2]))
    out_length = (x.shape[2] + 2 * PADDING - KERNEL) // STRIDE + 1
    y = krn.empty((rows.shape[0], out_length), dtype=T.f32, device=device)
    bench(avg_pool1d)(krn.tensor(rows, device=device), y, T.i64(KERNEL), T.i64(STRIDE), T.i64(PADDING))
    data.check(y.numpy().reshape(x.shape[0], x.shape[1], out_length))
