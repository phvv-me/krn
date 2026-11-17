"""KernelBench level 1, problem 92 in krn: one item per row, which writes each prefix before adding its own element.
The multi-block scan is the prefix-scan primitive (roadmap #prefix-scans), so each row stays in one item.
"""

from kbench import setup

import krn
from krn import Matrix, T, items, kernel


@kernel
def cumsum_exclusive_rows(x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    for r in items(x.shape[0]):
        acc = T.f32(0)
        for c in range(x.shape[1]):
            y[r, c] = acc
            acc = acc + x[r, c]


@setup
def check(data, bench, device):
    (x,) = data.inputs
    y = krn.empty((x.shape[0], x.shape[1]), dtype=T.f32, device=device)
    bench(cumsum_exclusive_rows)(krn.tensor(x, device=device), y)
    data.check(y.numpy())
