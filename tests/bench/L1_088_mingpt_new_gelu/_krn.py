"""KernelBench level 1, problem 88 in krn: MinGPT's tanh GELU with `math.tanh` on tiles of 4 rows by 1024 columns.

The constant 0.7978845608028654 is sqrt(2 / pi).
"""

from kbench import setup

import krn
from krn import Matrix, block, empty_like, kernel, math, pipelined
from krn import types as T


@kernel
def new_gelu(x: Matrix[T.f32]) -> Matrix[T.f32]:
    y = empty_like(x)
    rows = block.tile(4)
    for cs in pipelined(x.shape[1], 1024):
        v = x[rows, cs]
        y[rows, cs] = 0.5 * v * (1.0 + math.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)))
    return y


@setup
def check(data, bench, device):
    (x,) = data.inputs
    data.check(bench(new_gelu)(krn.tensor(x, device=device)).numpy())
