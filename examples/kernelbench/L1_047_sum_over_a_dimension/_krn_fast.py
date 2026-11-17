"""KernelBench level 1, problem 47 in krn, tile form: each block owns one batch row and 64 columns, and a pipelined loop
over the reduced axis sums 64-row tiles into a (1, 64) accumulator.
"""

import numpy as np
from kbench import setup

import krn
from krn import Tensor, Tiles, block, kernel, pipelined, zeros
from krn import types as T


@kernel
def sum_over_dim1(x: Tensor[T.f32, T.L[3]], out: Tensor[T.f32, T.L[3]]) -> None:
    b, cols = block.index().y, block.tile(64)
    total = zeros(T.f32, 1, 64)
    for r in pipelined(x.shape[1], 64):
        total += x[b, r, cols].sum(axis=0, keepdims=True)
    out[b, 0:1, cols] = total


@setup
def check(data, bench, device):
    (x,) = data.inputs
    out = krn.tensor(np.zeros((x.shape[0], 1, x.shape[2]), np.float32), device=device)
    launch = Tiles((x.shape[0], x.shape[2]), (1, 64))
    bench(sum_over_dim1[device])(krn.tensor(x, device=device), out, launch=launch)
    data.check(out.numpy())
