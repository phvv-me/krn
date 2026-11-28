"""KernelBench level 1, problem 47 in krn: one item per output (batch, j), which sums its column of dim1 entries as a
declared reduction over the input viewed as (batch, dim1, dim2), so the column is a strided tile of the input."""

from kbench import setup

import krn
from krn import Matrix, T, Tensor, items, kernel


@kernel
def sum_over_dim1(x: Tensor[T.f32, T.L[3]], y: Matrix[T.f32]) -> None:
    for b, j in items(y.shape[0], y.shape[1]):
        y[b, j] = x[b, :, j].sum()


@setup
def check(data, bench, device):
    (x,) = data.inputs
    y = krn.empty((x.shape[0], x.shape[2]), dtype=T.f32, device=device)
    bench(sum_over_dim1)(krn.tensor(x, device=device), y)
    data.check(y.numpy().reshape(x.shape[0], 1, x.shape[2]))
