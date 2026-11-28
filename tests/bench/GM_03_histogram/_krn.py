"""GPU MODE problem 3 in krn: each block counts its share of the codes into a histogram of its own in shared memory,
then adds each of its bins to the global counts once, one lane a bin, so the global atomics are BLOCKS x 256 rather
than one a code (the Triton version's pre-aggregation, in shared memory). A copy of the bins a warp was no faster on
the RTX 5080 (58.7 against 58.3 us, 2026-11-24): the loads, one 4-byte code a thread, bound it, not the adds."""

from kbench import setup

import krn
from krn import Blocks, T, Vector, atomic, block, grid, kernel, shared_array

BINS = 256  # one lane a bin
BLOCKS = 1024  # a few blocks an SM; each strides over the codes the grid shares


@kernel
def histogram(codes: Vector[T.f32], bins: Vector[T.u32], threads: int) -> None:
    local = shared_array(T.u32, BINS)
    lane = block.thread_rank()
    local[lane] = 0
    block.sync()
    for i in range(grid.thread_rank(), codes.shape[0], threads):  # the grid's threads, a step known at capture
        atomic.add(local, T.u32(codes[i]), 1)  # the float code truncates to its bin, as Triton's `.to(tl.int32)`
    block.sync()
    atomic.add(bins, lane, local[lane])


@setup
def check(data, bench, device):
    (codes,) = data.inputs
    bins = krn.zeros(BINS, dtype=T.u32, device=device)
    launch = Blocks(BLOCKS, threads=BINS)
    bench(histogram)(krn.tensor(codes, device=device), bins, BLOCKS * BINS, launch=launch)
    data.check(bins.numpy())
