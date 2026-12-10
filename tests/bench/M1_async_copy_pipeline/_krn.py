"""Correctness folder M1 (async copy pipeline) in krn: the 8 by 8 tile sums of common.py, looped over k as
`pipelined(K, 8)` with the stage count left to the compiler, with `stages=1`, with `stages=2` and with `stages=3`, each
checked against the same reference.

The tiles feed no matrix product, so the stage count is the steps each thread reads ahead in its registers, which
every device runs: the three-stage loop is the timed call, as it is in every competitor.
"""

from kbench import setup

import krn
from krn import Matrix, block, kernel, math, pipelined, zeros
from krn import types as T
from tests.bench.common.py.block_operands import measure, place_inputs


@kernel
def row_sums[E: T.fp](a: Matrix[E], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(8, 8)
    acc = zeros(T.i32, 8, 8)
    for ks in pipelined(a.shape[1], 8):
        acc += math.floor(a[rows, ks].to(T.f32)).to(T.i32)
    out[rows, cols] = acc


@kernel
def row_sums_staged[E: T.fp](a: Matrix[E], out: Matrix[T.i32], stages: int) -> None:
    rows, cols = block.tile(8, 8)
    acc = zeros(T.i32, 8, 8)
    for ks in pipelined(a.shape[1], 8, stages=stages):
        acc += math.floor(a[rows, ks].to(T.f32)).to(T.i32)
    out[rows, cols] = acc


@setup
def check(data, bench, device):
    (a,), unpack = place_inputs(data, device)
    chosen, one, two, three = (krn.zeros((a.shape[0], 8), dtype=T.i32, device=device) for _ in range(4))
    measure(bench, unpack, row_sums_staged, a, three, 3)
    row_sums(a, chosen)
    row_sums_staged(a, one, 1)
    row_sums_staged(a, two, 2)
    for out in (chosen, one, two, three):
        data.check(out.numpy().reshape(-1))
