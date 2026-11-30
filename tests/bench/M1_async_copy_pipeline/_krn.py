"""Correctness folder M1 (async copy pipeline) in krn: the 8 by 8 tile sums of common.py, looped over k as
`pipelined(K, 8)` with the stage count left to the compiler, with `stages=1`, with `stages=2` and with `stages=3`, each
checked against the same reference.

The tiles feed no matrix product, so the stage count is the steps each thread reads ahead in its registers, which
every device runs: the three-stage loop is the timed call, as it is in every competitor.
"""

import numpy as np
from kbench import setup

import krn
from krn import Matrix, block, kernel, pipelined, zeros
from krn import types as T


@kernel
def row_sums(a: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(8, 8)
    acc = zeros(T.i32, 8, 8)
    for ks in pipelined(a.shape[1], 8):
        acc += a[rows, ks]
    out[rows, cols] = acc


@kernel
def row_sums_staged(a: Matrix[T.i32], out: Matrix[T.i32], stages: int) -> None:
    rows, cols = block.tile(8, 8)
    acc = zeros(T.i32, 8, 8)
    for ks in pipelined(a.shape[1], 8, stages=stages):
        acc += a[rows, ks]
    out[rows, cols] = acc


@setup
def check(data, bench, device):
    (values,) = data.inputs
    a = krn.tensor(np.floor(values).astype(np.int32), device=device)
    chosen, one, two, three = (krn.zeros((values.shape[0], 8), dtype=T.i32, device=device) for _ in range(4))
    row_sums(a, chosen)
    row_sums_staged(a, one, 1)
    row_sums_staged(a, two, 2)
    bench(row_sums_staged)(a, three, 3)
    for out in (chosen, one, two, three):
        data.check(out.numpy().reshape(-1).astype(np.float64))
