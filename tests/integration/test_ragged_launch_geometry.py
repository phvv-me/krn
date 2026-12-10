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


@kernel
def counts(blocks: Vector[T.u32], threads: Vector[T.u64]) -> None:
    if grid.thread_rank() == 0:
        blocks[0] = grid.num_blocks()
        threads[0] = grid.num_threads()


def test_grid_counts_include_all_three_block_axes() -> None:
    for device in krn.devices():
        with device:
            blocks = np.zeros(1, dtype=np.uint32)
            threads = np.zeros(1, dtype=np.uint64)
            counts(blocks, threads, launch=Blocks(3, 2, 5, threads=32))
            assert blocks[0] == 30
            assert threads[0] == 960


def test_a_partial_last_block_writes_each_item_once_with_its_launch_ranks_on_every_device() -> None:
    for device in krn.devices():
        with device:
            for size in THREADS:
                for n in ITEMS:
                    blocks = -(-n // size)
                    out = np.zeros(n, np.uint64)
                    lane = np.zeros(n, np.uint32)
                    block_rank = np.zeros(n, np.uint32)
                    threads = np.zeros(n, np.uint32)
                    ranks(out, lane, block_rank, threads, launch=Blocks(blocks, threads=size))
                    index = np.arange(n)
                    where = f"n={n} threads={size} on {device}"
                    np.testing.assert_array_equal(out, index, err_msg=f"item written once, {where}")
                    np.testing.assert_array_equal(threads, np.full(n, size), err_msg=f"block size, {where}")
                    np.testing.assert_array_equal(lane, index % size, err_msg=f"lane, {where}")
                    np.testing.assert_array_equal(block_rank, index // size, err_msg=f"block rank, {where}")
