"""KernelBench level 1, problem 93 in krn: the running sum of the kept values along each row, a value the mask drops
counting as zero. The mask is applied before the declared scan `cumsum(1)` over the whole matrix, which the compiler
splits across blocks.
"""

from kbench import setup

import krn
from krn import Matrix, T, kernel, math


@kernel
def masked_cumsum_rows(x: Matrix[T.f32], mask: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    kept = math.where(mask[:, :] >= 0.5, x[:, :], 0.0)
    y[:, :] = kept.cumsum(1)


@setup
def check(data, bench, device):
    x, mask = data.inputs
    y = krn.empty((x.shape[0], x.shape[1]), dtype=T.f32, device=device)
    bench(masked_cumsum_rows)(krn.tensor(x, device=device), krn.tensor(mask, device=device), y)
    data.check(y.numpy())
