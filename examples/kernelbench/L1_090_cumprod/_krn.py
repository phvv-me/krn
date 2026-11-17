"""KernelBench level 1, problem 90 in krn: one item per row, which walks its row once and writes each running product.
The multi-block scan is the prefix-scan primitive (roadmap #prefix-scans), so each row stays in one item.
"""

from kbench import setup

import krn
from krn import Matrix, T, items, kernel


@kernel
def cumprod_rows(x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    for r in items(x.shape[0]):
        acc = T.f32(1)
        for c in range(x.shape[1]):
            acc = acc * x[r, c]
            y[r, c] = acc


@setup
def check(data, bench, device):
    (x,) = data.inputs
    y = krn.empty((x.shape[0], x.shape[1]), dtype=T.f32, device=device)
    bench(cumprod_rows)(krn.tensor(x, device=device), y)
    data.check(y.numpy())
