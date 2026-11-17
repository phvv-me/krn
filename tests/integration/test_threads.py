"""Threads, blocks and groups on every device `krn.devices()` lists: a block sums through shared memory, block votes
count and test their lanes, and cooperative groups reduce and scan, each checked against NumPy."""

import numpy as np
import pytest

import krn
from krn import Blocks, Vector, block, cg, grid, kernel, shared_array, thread
from krn import types as T
from krn.errors import CaptureError, TargetError
from krn.facts import catalog

SUM_THREADS = 256
SUM_LAUNCH = Blocks(3, threads=SUM_THREADS)
GROUP_LAUNCH = Blocks(5, threads=64)


@kernel
def block_sum(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    scratch = shared_array(T.f32, 256)
    t = thread.index().x
    i = grid.thread_rank()
    scratch[t] = x[i] if i < x.shape[0] else T.f32(0.0)
    block.sync()
    for step in range(8):
        stride = 128 >> step
        mine = scratch[t]
        partner = scratch[min(t + stride, 255)]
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


@kernel
def tile_sums(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    tile = cg.tiled_partition(cg.this_thread_block(), 8)
    i = grid.thread_rank()
    total = tile.reduce(x[i] if i < x.shape[0] else T.i32(0), cg.plus)
    if i < x.shape[0]:
        out[i] = total


@kernel
def block_scan(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    group = cg.this_thread_block()
    i = grid.thread_rank()
    scan = group.inclusive_scan(x[i] if i < x.shape[0] else T.i32(0), cg.plus)
    if i < x.shape[0]:
        out[i] = scan


def test_a_block_sum_through_shared_memory_stays_within_the_float32_bound_on_every_device() -> None:
    x = np.random.default_rng(5).standard_normal(700).astype(np.float32)
    padded = np.zeros(3 * SUM_THREADS, np.float64)
    padded[: x.size] = x
    exact = padded.reshape(3, SUM_THREADS).sum(1)
    bound = 8 * 2**-24 * np.abs(padded).reshape(3, SUM_THREADS).sum(1)
    for device in krn.devices():
        sums = np.zeros(3, np.float32)
        block_sum[device](x, sums, launch=SUM_LAUNCH)
        assert (np.abs(sums - exact) <= bound).all(), (sums, exact, bound)


def test_block_votes_count_and_test_their_positive_lanes_on_every_device() -> None:
    marks = np.where(np.arange(700) % 5 == 0, 1, -1).astype(np.int32)
    marks[256:512] = -1
    per_block = [int(np.count_nonzero(rows > 0)) for rows in np.split(marks, [256, 512])]
    entry = catalog.BY_NAME["block.count"]
    for device in krn.devices():
        counts, anyone = np.zeros(3, np.uint32), np.zeros(3, np.int32)
        if entry.available_on(device.target):
            block_votes[device](marks, counts, anyone, launch=SUM_LAUNCH)
            assert counts.tolist() == per_block
            assert anyone.tolist() == [int(n > 0) for n in per_block]
        else:  # a target whose catalog row does not list block.count refuses it by name, and the launch never runs
            with pytest.raises(TargetError, match=r"block\.count is not available on"):
                block_votes[device](marks, counts, anyone, launch=SUM_LAUNCH)


def test_cooperative_tile_sums_add_each_group_of_eight_lanes_on_every_device() -> None:
    values = (np.arange(300) % 7).astype(np.int32)
    padded = np.zeros(320, np.int32)
    padded[: values.size] = values
    for device in krn.devices():
        out = np.zeros_like(values)
        if device.target.warp_size >= 8:  # a tile of eight lanes is a power of two up to the warp
            tile_sums[device](values, out, launch=GROUP_LAUNCH)
            np.testing.assert_array_equal(out, np.repeat(padded.reshape(-1, 8).sum(1), 8)[: values.size])
        else:  # a narrower warp cannot hold the tile, so the static assert names the warp size and stops the launch
            with pytest.raises(CaptureError, match="power of two up to the target warp size"):
                tile_sums[device](values, out, launch=GROUP_LAUNCH)


def test_a_cooperative_inclusive_scan_over_each_block_matches_numpy_on_every_device() -> None:
    values = (np.arange(300) % 7).astype(np.int32)
    padded = np.zeros(320, np.int32)
    padded[: values.size] = values
    for device in krn.devices():
        out = np.zeros_like(values)
        block_scan[device](values, out, launch=GROUP_LAUNCH)
        np.testing.assert_array_equal(out, np.cumsum(padded.reshape(5, 64), axis=1).reshape(-1)[: values.size])
