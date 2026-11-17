"""Block barriers and block-shared arrays on every device `krn.devices()` lists, against NumPy. A barrier orders each
block's shared writes before its reads; a shared array belongs to one block, so blocks that run at once never see each
other's values. The host runs a block's threads in rounds, one round per barrier, so each barrier is a phase boundary
there too."""

import numpy as np

import krn
from krn import Blocks, Vector, block, grid, kernel, shared_array
from krn import types as T

THREADS = 8
BLOCKS = 16


@kernel
def reverse_each_block(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    tile = shared_array(T.f32, 8)
    i = grid.thread_rank()
    t = block.thread_rank()
    tile[t] = x[i]
    block.sync()
    out[i] = tile[7 - t]


@kernel
def two_rounds_of_shift(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    tile = shared_array(T.i32, 8)
    i = grid.thread_rank()
    t = block.thread_rank()
    tile[t] = x[i]
    block.sync()
    shifted = tile[(t + 1) % 8]
    block.sync()
    tile[t] = shifted + 1
    block.sync()
    out[i] = tile[(t + 2) % 8]


@kernel
def block_stamp(out: Vector[T.i32]) -> None:
    tile = shared_array(T.i32, 8)
    i = grid.thread_rank()
    t = block.thread_rank()
    tile[t] = T.i32(grid.block_rank())
    block.sync()
    out[i] = tile[7 - t]


def test_a_barrier_orders_each_blocks_shared_writes_before_its_reads_on_every_device() -> None:
    x = np.arange(BLOCKS * THREADS, dtype=np.float32)
    expected = x.reshape(BLOCKS, THREADS)[:, ::-1].reshape(-1)
    for device in krn.devices():
        out = np.zeros_like(x)
        reverse_each_block[device](x, out, launch=Blocks(BLOCKS, threads=THREADS))
        np.testing.assert_array_equal(out, expected, err_msg=str(device.target.arch))


def test_two_barriers_in_sequence_keep_each_round_separate_on_every_device() -> None:
    x = np.arange(BLOCKS * THREADS, dtype=np.int32)
    rows = x.reshape(BLOCKS, THREADS)
    after_round_one = np.roll(rows, -1, axis=1) + 1
    expected = np.roll(after_round_one, -2, axis=1).reshape(-1)
    for device in krn.devices():
        out = np.zeros_like(x)
        two_rounds_of_shift[device](x, out, launch=Blocks(BLOCKS, threads=THREADS))
        np.testing.assert_array_equal(out, expected, err_msg=str(device.target.arch))


def test_a_shared_array_belongs_to_one_block_even_when_blocks_run_at_once() -> None:
    expected = np.repeat(np.arange(BLOCKS, dtype=np.int32), THREADS)
    for device in krn.devices():
        for _ in range(5):
            out = np.zeros(BLOCKS * THREADS, np.int32)
            block_stamp[device](out, launch=Blocks(BLOCKS, threads=THREADS))
            np.testing.assert_array_equal(out, expected, err_msg=str(device.target.arch))


@kernel
def block_sum_through_shared(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    """A two-phase reduction: every thread stores its value, the barrier orders the stores before the reads, and
    thread 0 adds the block's values, so its result depends on the other threads' writes."""
    tile = shared_array(T.i32, 8)
    i = grid.thread_rank()
    t = block.thread_rank()
    tile[t] = x[i]
    block.sync()
    if t == 0:
        total = T.i32(0)
        for k in range(8):
            total += tile[k]
        out[grid.block_rank()] = total


def test_a_two_phase_block_sum_through_shared_memory_is_exact_on_every_device() -> None:
    x = np.arange(BLOCKS * THREADS, dtype=np.int32) * 3 - 17
    expected = x.reshape(BLOCKS, THREADS).sum(axis=1, dtype=np.int32)
    for device in krn.devices():
        out = np.zeros(BLOCKS, np.int32)
        block_sum_through_shared[device](x, out, launch=Blocks(BLOCKS, threads=THREADS))
        np.testing.assert_array_equal(out, expected, err_msg=str(device.target.arch))
