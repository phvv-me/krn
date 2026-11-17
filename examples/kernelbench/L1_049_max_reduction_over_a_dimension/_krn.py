"""KernelBench level 1, problem 49 in krn: one item per output element, which folds its window of the reduced
axis into a running maximum that starts at -inf, so the first element always wins.
"""

from kbench import setup

import krn
from krn import Matrix, T, Tensor, items, kernel, math


@kernel
def max_dim1(x: Tensor[T.f32, T.L[3]], y: Matrix[T.f32]) -> None:
    for b, c in items(y.shape[0], y.shape[1]):
        best = T.f32(-math.inf)
        for r in range(x.shape[1]):
            best = max(best, x[b, r, c])
        y[b, c] = best


@setup
def check(data, bench, device):
    (x,) = data.inputs
    y = krn.empty((x.shape[0], x.shape[2]), dtype=T.f32, device=device)
    bench(max_dim1)(krn.tensor(x, device=device), y)
    data.check(y.numpy())
