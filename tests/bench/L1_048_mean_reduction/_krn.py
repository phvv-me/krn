"""KernelBench level 1, problem 48 in krn: one item per output (batch, j), which takes the mean of its column of dim1
entries as a declared reduction over the input viewed as (batch, dim1, dim2)."""

from kbench import setup

import krn
from krn import Matrix, T, Tensor, items, kernel


@kernel
def mean_over_dim1(x: Tensor[T.f32, T.L[3]], y: Matrix[T.f32]) -> None:
    for b, j in items(y.shape[0], y.shape[1]):
        y[b, j] = x[b, :, j].mean()


@setup
def check(data, bench, device):
    (x,) = data.inputs
    y = krn.empty((x.shape[0], x.shape[2]), dtype=T.f32, device=device)
    bench(mean_over_dim1)(krn.tensor(x, device=device), y)
    data.check(y.numpy())
