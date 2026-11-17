"""KernelBench level 1, problem 25 in krn: Swish, one item per element, written to an out-parameter."""

from kbench import setup

import krn
from krn import Matrix, T, items, kernel, math


@kernel
def swish(x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    for r, c in items(x.shape[0], x.shape[1]):
        y[r, c] = x[r, c] * math.sigmoid(x[r, c])


@setup
def check(data, bench, device):
    (x,) = data.inputs
    y = krn.empty((x.shape[0], x.shape[1]), dtype=T.f32, device=device)
    bench(swish)(krn.tensor(x, device=device), y)
    data.check(y.numpy())
