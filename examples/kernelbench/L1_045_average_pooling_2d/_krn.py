"""KernelBench level 1, problem 45 in krn: 2D average pooling over each (batch, channel) plane, one item per output
element. Each item sums its square window in two loops and divides by the window's size. The windows tile the input,
so no tap falls outside it."""

import numpy as np
from kbench import setup

import krn
from krn import T, Tensor, items, kernel

KERNEL, STRIDE = 11, 11


@kernel
def avg_pool2d(x: Tensor[T.f32, T.L[3]], y: Tensor[T.f32, T.L[3]], kernel_size: T.i64, stride: T.i64) -> None:
    for n, r, c in items(y.shape[0], y.shape[1], y.shape[2]):
        total = T.f32(0)
        for u in range(kernel_size):
            for v in range(kernel_size):
                total += x[n, r * stride + u, c * stride + v]
        y[n, r, c] = total / T.f32(kernel_size * kernel_size)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    planes = np.ascontiguousarray(x.reshape(-1, x.shape[2], x.shape[3]))
    out_height = (x.shape[2] - KERNEL) // STRIDE + 1
    out_width = (x.shape[3] - KERNEL) // STRIDE + 1
    y = krn.empty((planes.shape[0], out_height, out_width), dtype=T.f32, device=device)
    bench(avg_pool2d)(krn.tensor(planes, device=device), y, T.i64(KERNEL), T.i64(STRIDE))
    data.check(y.numpy().reshape(x.shape[0], x.shape[1], out_height, out_width))
