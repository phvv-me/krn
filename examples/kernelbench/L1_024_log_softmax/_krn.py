"""KernelBench level 1, problem 24 in krn: one item per row. The item walks its row once with the online maximum and
scaled sum, then walks it again to write each value minus the maximum minus the log of the sum.
"""

from kbench import setup

import krn
from krn import Matrix, T, items, kernel, math


@kernel
def log_softmax_rows(x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    for r in items(x.shape[0]):
        peak = x[r, 0]
        total = T.f32(0)
        for c in range(x.shape[1]):
            new = max(peak, x[r, c])
            total = total * math.exp(peak - new) + math.exp(x[r, c] - new)
            peak = new
        for c in range(x.shape[1]):
            y[r, c] = x[r, c] - peak - math.log(total)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    y = krn.empty((x.shape[0], x.shape[1]), dtype=T.f32, device=device)
    bench(log_softmax_rows)(krn.tensor(x, device=device), y)
    data.check(y.numpy())
