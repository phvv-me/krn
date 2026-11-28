"""KernelBench level 1, problem 49 in krn: one item per output element, the maximum of its column of the reduced axis
as a declared reduction, which the compiler plans.
"""

from kbench import setup

import krn
from krn import Matrix, T, Tensor, items, kernel


@kernel
def max_dim1(x: Tensor[T.f32, T.L[3]], y: Matrix[T.f32]) -> None:
    for b, c in items(y.shape[0], y.shape[1]):
        y[b, c] = x[b, :, c].max()


@setup
def check(data, bench, device):
    (x,) = data.inputs
    y = krn.empty((x.shape[0], x.shape[2]), dtype=T.f32, device=device)
    bench(max_dim1)(krn.tensor(x, device=device), y)
    data.check(y.numpy())
