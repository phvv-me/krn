"""KernelBench level 1, problem 89 in krn, the written-kernel route: the running sum along each row, one item per row.
An item carries its total down the row and writes each prefix as it reaches it. The block scan over 256-lane chunks,
one block per row, is `_krn_fast.py`. `_krn_library.py` is the library route, `x.cumsum(axis=1)`.
"""

import numpy as np
from kbench import setup

from krn import Matrix, T, items, kernel, tensor


@kernel
def cumsum_rows(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for r in items(x.shape[0]):
        total = T.f32(0)
        for c in range(x.shape[1]):
            total += x[r, c]
            out[r, c] = total


@setup
def check(data, bench, device):
    (x,) = data.inputs
    out = tensor(np.zeros(x.shape, np.float32), device=device)
    bench(cumsum_rows[device])(tensor(x, device=device), out)
    data.check(out.numpy())
