"""KernelBench level 1, problem 92 in krn: each prefix is written before its own element is added, the declared
exclusive scan `cumsum(1, exclusive=True)` over the whole matrix, which the compiler splits across blocks.
"""

from kbench import setup

import krn
from krn import Matrix, T, kernel


@kernel
def cumsum_exclusive_rows(x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    y[:, :] = x[:, :].cumsum(1, exclusive=True)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    y = krn.empty((x.shape[0], x.shape[1]), dtype=T.f32, device=device)
    bench(cumsum_exclusive_rows)(krn.tensor(x, device=device), y)
    data.check(y.numpy())
