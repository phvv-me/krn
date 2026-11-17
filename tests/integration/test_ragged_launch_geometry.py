"""Explicit launches of `Blocks(ceil(n / threads), threads=threads)` whose last block is partial, on every device
`krn.devices()` lists: block sizes 32, 64, 128 and 256, and item counts from one below a block to a few blocks past it.
Each item is written exactly once by the thread whose rank it is, and each thread's block rank, lane and block size are
read against the launch arithmetic: block `i // threads`, lane `i % threads`. Threads past the last item do nothing."""

import numpy as np

import krn
from krn import Blocks, Vector, block, grid, kernel
from krn import types as T

THREADS = (32, 64, 128, 256)
ITEMS = (1, 31, 32, 33, 127, 128, 129, 255, 256, 257, 1000, 1023, 1025)


@kernel
def ranks(out: Vector[T.u64], lane: Vector[T.u32], block_rank: Vector[T.u32], threads: Vector[T.u32]) -> None:
    i = grid.thread_rank()
    if i < out.shape[0]:
        out[i] = i
        lane[i] = block.thread_rank()
        block_rank[i] = grid.block_rank()
        threads[i] = block.num_threads()


def test_a_partial_last_block_writes_each_item_once_with_its_launch_ranks_on_every_device() -> None:
    for device in krn.devices():
        for size in THREADS:
            for n in ITEMS:
                blocks = -(-n // size)
                out = np.zeros(n, np.uint64)
                lane = np.zeros(n, np.uint32)
                block_rank = np.zeros(n, np.uint32)
                threads = np.zeros(n, np.uint32)
                ranks[device](out, lane, block_rank, threads, launch=Blocks(blocks, threads=size))
                index = np.arange(n)
                where = f"n={n} threads={size} on {device}"
                np.testing.assert_array_equal(out, index, err_msg=f"item written once, {where}")
                np.testing.assert_array_equal(threads, np.full(n, size), err_msg=f"block size, {where}")
                np.testing.assert_array_equal(lane, index % size, err_msg=f"lane, {where}")
                np.testing.assert_array_equal(block_rank, index // size, err_msg=f"block rank, {where}")
