"""KernelBench level 1, problem 93 in krn: one item per row, which walks its row once, adding each kept element into the
running sum and writing the sum after every element. The multi-block scan is the prefix-scan primitive (roadmap
#prefix-scans), so each row stays in one item.
"""

from kbench import setup

import krn
from krn import Matrix, T, items, kernel


@kernel
def masked_cumsum_rows(x: Matrix[T.f32], mask: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    for r in items(x.shape[0]):
        acc = T.f32(0)
        for c in range(x.shape[1]):
            if mask[r, c] >= 0.5:
                acc = acc + x[r, c]
            y[r, c] = acc


@setup
def check(data, bench, device):
    x, mask = data.inputs
    y = krn.empty((x.shape[0], x.shape[1]), dtype=T.f32, device=device)
    bench(masked_cumsum_rows)(krn.tensor(x, device=device), krn.tensor(mask, device=device), y)
    data.check(y.numpy())
