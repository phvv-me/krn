"""GPU MODE problem 5 in krn: one block per run of elements. The block's lanes share the run, lane k taking elements
k, k + lanes and so on, a block reduction joins their partial sums, and one lane adds the block's sum into the
one-element accumulator with an atomic add: one atomic per block, where one per element makes every thread wait on
the same word."""

from kbench import setup

import krn
from krn import Blocks, Const, T, Vector, atomic, block, cg, kernel

LANES, RUN = 1024, 16


@kernel
def total(x: Vector[T.f32], out: Vector[T.f32], lanes: Const[int], run: Const[int]) -> None:
    group = cg.this_thread_block()
    start, lane = block.index().x * lanes * run, block.thread_rank()
    part = T.f32(0)
    for i in range(start + lane, min(start + lanes * run, x.shape[0]), lanes):
        part += x[i]
    part = group.reduce(part, cg.plus)
    if lane == 0:
        atomic.add(out, 0, part)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    out = krn.zeros(1, dtype=T.f32, device=device)
    launch = Blocks(-(-x.size // (LANES * RUN)), threads=LANES)
    bench(total[device])(krn.tensor(x, device=device), out, LANES, RUN, launch=launch)
    data.check(out.numpy())
