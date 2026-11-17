"""KernelBench level 1, problem 88 in krn, the written-kernel route: MinGPT's tanh GELU, one item per element, written
to an out-parameter. The constant 0.7978845608028654 is sqrt(2 / pi). The tile form, 4 rows by 1024 columns per block,
is `_krn_fast.py`.
"""

from kbench import setup

import krn
from krn import Matrix, T, items, kernel, math


@kernel
def new_gelu(x: Matrix[T.f32], y: Matrix[T.f32]) -> None:
    for r, c in items(x.shape[0], x.shape[1]):
        v = x[r, c]
        y[r, c] = 0.5 * v * (1.0 + math.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)))


@setup
def check(data, bench, device):
    (x,) = data.inputs
    y = krn.empty((x.shape[0], x.shape[1]), dtype=T.f32, device=device)
    bench(new_gelu)(krn.tensor(x, device=device), y)
    data.check(y.numpy())
