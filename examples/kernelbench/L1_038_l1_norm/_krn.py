"""KernelBench level 1, problem 38 in krn: one row per item, its mean of absolute values in a loop, then the divide."""

from kbench import setup

import krn
from krn import Items, Matrix, T, items, kernel


@kernel
def l1_norm(x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    dim = T.f32(x.shape[1])
    for r in items(x.shape[0]):
        total = T.f32(0)
        for c in range(x.shape[1]):
            total += abs(x[r, c])
        mean = total / dim
        for c in range(x.shape[1]):
            y[r, c] = x[r, c] / mean


@setup
def check(data, bench, device):
    (x,) = data.inputs
    y = krn.empty((x.shape[0], x.shape[1]), dtype=T.f32, device=device)
    bench(l1_norm)(krn.tensor(x, device=device), y, launch=Items(x.shape[0]))
    data.check(y.numpy())
