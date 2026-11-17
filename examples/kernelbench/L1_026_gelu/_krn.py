"""KernelBench level 1, problem 26 in krn, the written-kernel route: the exact GELU through `math.gelu`, one item per
element, written to an out-parameter. The tile form, 4 rows by 1024 columns per block, is `_krn_fast.py`.
"""

from kbench import setup

import krn
from krn import Matrix, T, items, kernel, math


@kernel
def gelu(x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    for r, c in items(x.shape[0], x.shape[1]):
        y[r, c] = math.gelu(x[r, c])


@setup
def check(data, bench, device):
    (x,) = data.inputs
    y = krn.empty((x.shape[0], x.shape[1]), dtype=T.f32, device=device)
    bench(gelu)(krn.tensor(x, device=device), y)
    data.check(y.numpy())
