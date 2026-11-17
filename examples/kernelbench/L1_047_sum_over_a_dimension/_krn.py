"""KernelBench level 1, problem 47 in krn, the written-kernel route: the sum over the middle axis, one item per output
element. Each item folds its column in order, and neighboring items read neighboring columns. The tile form, 64 columns
per block with 64-row tiles, is `_krn_fast.py`.
"""

import numpy as np
from kbench import setup

from krn import T, Tensor, items, kernel, tensor


@kernel
def sum_dim1(x: Tensor[T.f32, T.L[3]], out: Tensor[T.f32, T.L[3]]) -> None:
    for b, c in items(out.shape[0], out.shape[2]):
        out[b, 0, c] = sum(x[b, r, c] for r in range(x.shape[1]))


@setup
def check(data, bench, device):
    (x,) = data.inputs
    out = tensor(np.zeros((x.shape[0], 1, x.shape[2]), np.float32), device=device)
    bench(sum_dim1[device])(tensor(x, device=device), out)
    data.check(out.numpy())
