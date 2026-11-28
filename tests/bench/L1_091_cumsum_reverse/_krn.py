"""KernelBench level 1, problem 91 in krn: the suffix sum of each row, the declared scan over the whole matrix with each
row flipped before and after the scan, `flip(1).cumsum(1).flip(1)`, which the compiler splits across blocks.
"""

from kbench import setup

import krn
from krn import Matrix, T, kernel


@kernel
def cumsum_reverse_rows(x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    y[:, :] = x[:, :].flip(1).cumsum(1).flip(1)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    y = krn.empty((x.shape[0], x.shape[1]), dtype=T.f32, device=device)
    bench(cumsum_reverse_rows)(krn.tensor(x, device=device), y)
    data.check(y.numpy())
