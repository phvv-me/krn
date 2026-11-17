"""Thread, block and grid coordinates at launches over one block, and a sleep that returns on every device
`krn.devices()` lists but Apple, which refuses it by name. Each check is read against the rank arithmetic of the launch,
never against krn: the block size comes from the kernel's own `block.num_threads()`, so the test holds on a target whose
default block differs."""

import numpy as np
import pytest

import krn
from krn import Items, Vector, block, grid, items, kernel, sleep
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import Apple


@kernel
def ranks(out: Vector[T.u64], lane: Vector[T.u32], block_rank: Vector[T.u32], threads: Vector[T.u32]) -> None:
    i = grid.thread_rank()
    if i < out.shape[0]:
        out[i] = i
        lane[i] = block.thread_rank()
        block_rank[i] = grid.block_rank()
        threads[i] = block.num_threads()


@kernel
def items_cover(out: Vector[T.u32]) -> None:
    for i in items(out.shape[0]):
        out[i] = 1


@kernel
def napping(out: Vector[T.u32]) -> None:
    i = grid.thread_rank()
    if i < out.shape[0]:
        sleep(1000)
        out[i] = i.to(T.u32)


def test_grid_and_block_ranks_are_the_launch_arithmetic_at_sizes_over_one_block_on_every_device() -> None:
    for n in (256, 300, 1000, 1025):
        for device in krn.devices():
            grank = np.zeros(n, np.uint64)
            lane = np.zeros(n, np.uint32)
            block_rank = np.zeros(n, np.uint32)
            threads = np.zeros(n, np.uint32)
            ranks[device](grank, lane, block_rank, threads, launch=Items(n))
            size = int(threads[0])
            index = np.arange(n)
            assert (grank == index).all(), (n, device.target.arch)
            assert (lane == index % size).all(), (n, device.target.arch)
            assert (block_rank == index // size).all(), (n, device.target.arch)


def test_an_items_loop_handles_every_item_exactly_once_at_sizes_over_one_block_on_every_device() -> None:
    for n in (300, 1000, 1025):
        for device in krn.devices():
            out = np.zeros(n, np.uint32)
            items_cover[device](out, launch=Items(n))
            assert (out == 1).all(), (n, device.target.arch, np.nonzero(out != 1)[0][:5])


def test_a_sleep_returns_and_the_kernel_stores_its_result_on_every_device() -> None:
    n = 300
    for device in krn.devices():
        out = np.zeros(n, np.uint32)
        if isinstance(device.target, Apple):
            with pytest.raises(TargetError, match="sleep is not available on apple"):
                napping[device](out, launch=Items(n))
            continue
        napping[device](out, launch=Items(n))
        assert (out == np.arange(n, dtype=np.uint32)).all(), device.target.arch
