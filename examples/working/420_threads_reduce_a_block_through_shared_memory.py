"""A block-wide sum and vote through shared memory and barriers, run on the card, thread by thread

Threads of a block share an array (`shared_array`), and `block.sync()` makes every thread wait until all have arrived.
The reduction halves the active threads each round, with a barrier between rounds, so a thread never reads a slot its
neighbor has not written. `block.count` and `block.any` are barriers that also return a vote over the block. Each
round reads its operands, passes a barrier, then writes, because capture refuses a write to a shared array that an
unbarriered read of it precedes. The 256 threads and the 8 halving rounds are spelled in the kernel: a kernel reads no
module variable, and a bracket carries a configuration or a launch geometry, not both. The 700 values fill three
blocks, so the last block is ragged: its lanes past the end contribute 0. Each block sum is checked against float64
with the bound of a pairwise tree of depth 8: 8 * 2**-24 * sum|x|, which uses sum|x| because the sum itself can be
much smaller than its terms.

Milestone: 4
Topics: shared memory, barriers, block votes, ragged blocks
Needs: 415_threads_store_keys_in_fixed_hash_tables
"""

import logging

import numpy as np

import krn
from krn import Blocks, Vector, block, grid, kernel, shared_array, thread
from krn import types as T

log = logging.getLogger("420_threads_reduce_a_block_through_shared_memory")
THREADS = 256
LAUNCH = Blocks(3, threads=THREADS)


@kernel
def block_sum(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    scratch = shared_array(T.f32, 256)
    t = thread.index().x
    i = grid.thread_rank()
    scratch[t] = x[i] if i < x.shape[0] else T.f32(0.0)
    block.sync()
    for step in range(8):  # log2(256): each round halves the active lanes
        stride = 128 >> step
        mine = scratch[t]
        partner = scratch[min(t + stride, 255)]  # lanes past the half read a slot they do not use
        block.sync()
        if t < stride:
            scratch[t] = mine + partner
        block.sync()
    if t == 0:
        out[block.index().x] = scratch[0]


@kernel
def block_votes(x: Vector[T.i32], counts: Vector[T.u32], anyone: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    positive = T.u1(i < x.shape[0] and x[i] > 0)
    n = block.count(positive)
    some = block.any(positive)
    if thread.index().x == 0:
        counts[block.index().x] = n
        anyone[block.index().x] = T.i32(1) if some else T.i32(0)


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"

    x = np.random.default_rng(5).standard_normal(700).astype(np.float32)
    sums = np.zeros(3, np.float32)
    block_sum[device](x, sums, launch=LAUNCH)
    padded = np.zeros(3 * THREADS, np.float64)
    padded[: x.size] = x
    exact = padded.reshape(3, THREADS).sum(1)
    bound = 8 * 2**-24 * np.abs(padded).reshape(3, THREADS).sum(1)
    error = np.abs(sums - exact)
    log.info("%s block sums: abs error %s, bound %s", level, error.tolist(), bound.tolist())
    assert (error <= bound).all(), (error, bound)

    marks = np.where(np.arange(700) % 5 == 0, 1, -1).astype(np.int32)
    marks[256:512] = -1  # the middle block holds no positive value
    counts, anyone = np.zeros(3, np.uint32), np.zeros(3, np.int32)
    block_votes[device](marks, counts, anyone, launch=LAUNCH)
    per_block = [int(np.count_nonzero(rows > 0)) for rows in np.split(marks, [256, 512])]
    assert counts.tolist() == per_block, counts.tolist()
    assert anyone.tolist() == [int(n > 0) for n in per_block], anyone.tolist()
    log.info("%s positive per block %s, any positive %s", level, counts.tolist(), anyone.tolist())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
