"""KernelBench level 1, problem 39 in krn: one row per item, its sum of squares in a loop, then the divide by
the root."""

from kbench import setup

import krn
from krn import Items, Matrix, T, items, kernel, math


@kernel
def l2_norm(x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    for r in items(x.shape[0]):
        total = T.f32(0)
        for c in range(x.shape[1]):
            total += x[r, c] * x[r, c]
        root = math.sqrt(total)
        for c in range(x.shape[1]):
            y[r, c] = x[r, c] / root


@setup
def check(data, bench, device):
    (x,) = data.inputs
    y = krn.empty((x.shape[0], x.shape[1]), dtype=T.f32, device=device)
    bench(l2_norm)(krn.tensor(x, device=device), y, launch=Items(x.shape[0]))
    data.check(y.numpy())
