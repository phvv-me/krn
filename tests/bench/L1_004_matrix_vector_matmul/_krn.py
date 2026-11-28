"""KernelBench level 1, problem 4 in krn: one block a row of A, its lanes striding along the row so neighboring lanes
read neighboring addresses, each summing its products, then the block's reduction into the row's entry of y.
The result is one column of M entries, as the problem's (M, 1) output."""

from kbench import setup

import krn
from krn import Blocks, Matrix, T, Vector, block, cg, kernel

LANES = 512


@kernel
def matvec(a: Matrix[T.f32], x: Vector[T.f32], y: Vector[T.f32], lanes: int) -> None:
    r, lane = block.index().x, block.thread_rank()
    total = 0.0
    for k in range(lane, a.shape[1], lanes):
        total += a[r, k] * x[k]
    total = cg.this_thread_block().reduce(total, cg.plus)
    if lane == 0:
        y[r] = total


@setup
def check(data, bench, device):
    a, x = data.inputs
    y = krn.empty(a.shape[0], dtype=T.f32, device=device)
    launch = Blocks(a.shape[0], threads=LANES)
    bench(matvec)(krn.tensor(a, device=device), krn.tensor(x, device=device), y, LANES, launch=launch)
    data.check(y.numpy().reshape(a.shape[0], 1))
