"""KernelBench level 1, problem 23 in krn, the written-kernel route: the softmax of each row, one item per row.
An item walks its row once with the online maximum and scaled sum, then walks it again to write the normalized values.
The tile form, four rows per block in 1024-column chunks, is `_krn_fast.py`.
`_krn_library.py` is the library route, `x.softmax(axis=1)`.
"""

import numpy as np
from kbench import setup

from krn import Matrix, T, items, kernel, math, tensor


@kernel
def softmax_rows(x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    for r in items(x.shape[0]):
        peak = x[r, 0]
        total = T.f32(0)
        for c in range(x.shape[1]):
            new = max(peak, x[r, c])
            total = total * math.exp(peak - new) + math.exp(x[r, c] - new)
            peak = new
        for c in range(x.shape[1]):
            y[r, c] = math.exp(x[r, c] - peak) / total


@setup
def check(data, bench, device):
    (x,) = data.inputs
    y = tensor(np.zeros(x.shape, np.float32), device=device)
    bench(softmax_rows[device])(tensor(x, device=device), y)
    data.check(y.numpy())
