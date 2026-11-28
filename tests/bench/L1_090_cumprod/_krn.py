"""KernelBench level 1, problem 90 in krn: the running product along each row, the declared scan `cumprod(1)` over the
whole matrix, which the compiler splits across blocks.
"""

from kbench import setup

import krn
from krn import Matrix, T, kernel


@kernel
def cumprod_rows(x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    y[:, :] = x[:, :].cumprod(1)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    y = krn.empty((x.shape[0], x.shape[1]), dtype=T.f32, device=device)
    bench(cumprod_rows)(krn.tensor(x, device=device), y)
    data.check(y.numpy())
