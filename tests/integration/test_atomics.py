"""Atomic updates from every thread of a launch, on every device `krn.devices()` lists, each checked against NumPy: a
histogram counts exactly, a running maximum keeps the largest value, tickets wrap at their limit, and a lock admits
exactly one winner."""

import numpy as np

import krn
from krn import Blocks, Items, Vector, atomic, block, grid, kernel, shared_array
from krn import types as T
from krn.lang.nv import atomic_block


@kernel
def histogram(values: Vector[T.i32], bins: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    if i < values.shape[0]:
        atomic.add(bins, values[i], 1)


@kernel
def running_max(x: Vector[T.f32], best: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        atomic.max(best, 0, x[i])


@kernel
def tickets(limit: T.u32, counter: Vector[T.u32], mine: Vector[T.u32]) -> None:
    i = grid.thread_rank()
    if i < mine.shape[0]:
        mine[i] = atomic.inc(counter, 0, limit)


@kernel
def take_lock(lock: Vector[T.i32], winners: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    if i < winners.shape[0]:
        old = atomic.cas(lock, 0, 0, 1)
        atomic.add(winners, 0, 1 if old == 0 else 0)


def test_a_histogram_counts_every_value_exactly_on_every_device() -> None:
    values = np.random.default_rng(0).integers(0, 16, 1000).astype(np.int32)
    for device in krn.devices():
        bins = np.zeros(16, np.int32)
        histogram[device](values, bins, launch=Items(values.size))
        np.testing.assert_array_equal(bins, np.bincount(values, minlength=16))


def test_a_running_maximum_equals_the_maximum_of_its_inputs_on_every_device() -> None:
    x = np.random.default_rng(1).standard_normal(500).astype(np.float32)
    for device in krn.devices():
        best = np.full(1, -np.inf, np.float32)
        running_max[device](x, best, launch=Items(x.size))
        assert best[0] == x.max(), (best[0], x.max())


def test_a_running_maximum_drops_a_nan_contribution_as_numpy_fmax_does_on_every_device() -> None:
    """A float atomic maximum follows NVIDIA's atom.max.f32 on every device: a NaN contribution is missing data, so the
    running maximum of these values is 7.0 whatever order the threads add, as np.fmax.reduce gives it."""
    x = np.array([1.0, np.nan, 3.0, -2.0, 0.5, 7.0], np.float32)
    want = np.fmax.reduce(x, keepdims=True)
    for device in krn.devices():
        best = np.full(1, -np.inf, np.float32)
        running_max[device](x, best, launch=Items(x.size))
        np.testing.assert_array_equal(best, want, err_msg=f"running maximum with a NaN on {device}")


def test_tickets_from_a_limited_counter_cover_each_value_evenly_on_every_device() -> None:
    for device in krn.devices():
        counter, mine = np.zeros(1, np.uint32), np.zeros(300, np.uint32)
        tickets[device](3, counter, mine, launch=Items(mine.size))
        assert sorted(mine.tolist()) == sorted(i % 4 for i in range(300)), mine.tolist()
        assert counter[0] == 300 % 4


def test_a_compare_and_swap_lock_admits_exactly_one_winner_on_every_device() -> None:
    for device in krn.devices():
        lock, winners = np.zeros(1, np.int32), np.zeros(1, np.int32)
        take_lock[device](lock, winners, launch=Items(300))
        assert winners[0] == 1, winners[0]


@kernel
def block_histogram(values: Vector[T.i32], out: Vector[T.i32]) -> None:
    bins = shared_array(T.i32, 4)
    t = block.thread_rank()
    if t < 4:
        bins[t] = 0
    block.sync()
    atomic_block.add(bins[values[grid.thread_rank()] % 4], 1)
    block.sync()
    if t < 4:
        out[grid.block_rank() * 4 + t] = bins[t]


def test_a_block_scope_atomic_on_shared_memory_counts_each_block_on_every_device() -> None:
    """Block-scope atomics on block-shared bins: each block counts its own threads' values modulo 4, and no block sees
    another block's count."""
    rng = np.random.default_rng(5)
    threads, blocks = 8, 16
    values = rng.integers(0, 64, blocks * threads).astype(np.int32)
    expected = np.stack([np.bincount(row % 4, minlength=4) for row in values.reshape(blocks, threads)]).reshape(-1)
    for device in krn.devices():
        out = np.zeros(blocks * 4, np.int32)
        block_histogram[device](values, out, launch=Blocks(blocks, threads=threads))
        np.testing.assert_array_equal(out, expected.astype(np.int32), err_msg=str(device.target.arch))


@kernel
def block_scope_ops(values: Vector[T.i32], out: Vector[T.i32], tally_out: Vector[T.u32]) -> None:
    bins = shared_array(T.i32, 10)
    tally = shared_array(T.u32, 2)
    t = block.thread_rank()
    v = values[grid.thread_rank()]
    if t < 10:
        bins[t] = 0
    if t < 2:
        tally[t] = 0
    block.sync()
    if t == 3:
        bins[3] = 1000
    block.sync()
    if t == 4:
        bins[4] = -1
    block.sync()
    atomic_block.add(bins[0], 1)
    atomic_block.sub(bins[1], 1)
    atomic_block.max(bins[2], v)
    atomic_block.min(bins[3], v)
    atomic_block.and_(bins[4], v)
    atomic_block.or_(bins[5], v)
    atomic_block.xor(bins[6], v)
    atomic_block.exch(bins[7], v)
    atomic_block.inc(tally[0], 1000)
    atomic_block.dec(tally[1], 1000)
    old = atomic_block.cas(bins[8], 0, 1)
    if old == 0:
        atomic_block.add(bins[9], 1)
    block.sync()
    if t < 10:
        out[grid.block_rank() * 10 + t] = bins[t]
    if t < 2:
        tally_out[grid.block_rank() * 2 + t] = tally[t]


def test_every_block_scope_atomic_row_updates_shared_bins_as_its_operation_on_every_device() -> None:
    rng = np.random.default_rng(17)
    threads, blocks = 16, 8
    values = rng.integers(0, 64, blocks * threads).astype(np.int32)
    per_block = values.reshape(blocks, threads)
    reduced = {
        "max": per_block.max(axis=1),
        "min": per_block.min(axis=1),
        "and": np.bitwise_and.reduce(per_block, axis=1),
        "or": np.bitwise_or.reduce(per_block, axis=1),
        "xor": np.bitwise_xor.reduce(per_block, axis=1),
    }
    for device in krn.devices():
        out = np.zeros(blocks * 10, np.int32)
        tally = np.zeros(blocks * 2, np.uint32)
        block_scope_ops[device](values, out, tally, launch=Blocks(blocks, threads=threads))
        bins = out.reshape(blocks, 10)
        arch = str(device.target.arch)
        np.testing.assert_array_equal(bins[:, 0], threads, err_msg=f"add on {arch}")
        np.testing.assert_array_equal(bins[:, 1], -threads, err_msg=f"sub on {arch}")
        np.testing.assert_array_equal(bins[:, 2], reduced["max"], err_msg=f"max on {arch}")
        np.testing.assert_array_equal(bins[:, 3], reduced["min"], err_msg=f"min on {arch}")
        np.testing.assert_array_equal(bins[:, 4], reduced["and"], err_msg=f"and on {arch}")
        np.testing.assert_array_equal(bins[:, 5], reduced["or"], err_msg=f"or on {arch}")
        np.testing.assert_array_equal(bins[:, 6], reduced["xor"], err_msg=f"xor on {arch}")
        for block_index in range(blocks):
            assert bins[block_index, 7] in per_block[block_index], f"exch on {arch}"
        np.testing.assert_array_equal(bins[:, 8], 1, err_msg=f"cas on {arch}")
        np.testing.assert_array_equal(bins[:, 9], 1, err_msg=f"cas winners on {arch}")
        tally = tally.reshape(blocks, 2)
        np.testing.assert_array_equal(tally[:, 0], threads, err_msg=f"inc on {arch}")
        np.testing.assert_array_equal(tally[:, 1], 1000 - (threads - 1), err_msg=f"dec on {arch}")
