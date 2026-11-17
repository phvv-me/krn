"""KernelBench level 1, problem 46 in krn: 3D average pooling over each (batch, channel) volume, one item per output
element. Each item sums the taps of its cubic window that fall in the input, in three loops, and divides by the
kernel volume: the padded taps are zeros, so they add nothing."""

import numpy as np
from kbench import setup

import krn
from krn import T, Tensor, items, kernel

KERNEL, STRIDE, PADDING = 3, 2, 1


@kernel
def avg_pool3d(
    x: Tensor[T.f32, T.L[4]],
    y: Tensor[T.f32, T.L[4]],
    kernel_size: T.i64,
    stride: T.i64,
    padding: T.i64,
) -> None:
    for n, a, b, c in items(y.shape[0], y.shape[1], y.shape[2], y.shape[3]):
        total = T.f32(0)
        for u in range(kernel_size):
            for v in range(kernel_size):
                for w in range(kernel_size):
                    i = a * stride - padding + u
                    j = b * stride - padding + v
                    k = c * stride - padding + w
                    if i >= 0 and i < x.shape[1] and j >= 0 and j < x.shape[2] and k >= 0 and k < x.shape[3]:
                        total += x[n, i, j, k]
        y[n, a, b, c] = total / T.f32(kernel_size * kernel_size * kernel_size)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    volumes = np.ascontiguousarray(x.reshape(-1, *x.shape[2:]))
    out = [(size + 2 * PADDING - KERNEL) // STRIDE + 1 for size in x.shape[2:]]
    y = krn.empty((volumes.shape[0], *out), dtype=T.f32, device=device)
    bench(avg_pool3d)(krn.tensor(volumes, device=device), y, T.i64(KERNEL), T.i64(STRIDE), T.i64(PADDING))
    data.check(y.numpy().reshape(x.shape[0], x.shape[1], *out))
