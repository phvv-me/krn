"""Atomic adds under contention on every device `krn.devices()` lists: 65536 threads, in every block of the launch, each
add one to one of 8 cells. Each cell's count equals its number of adds exactly, and the old values its adds returned
are 0, 1, ..., count - 1 in some order: no two adds read the same old value, and none is lost. The counts stay below
2**24, where float32 holds every integer, so the float32 check is exact too. A device that refuses an atomic by name
counts it as not run (tests.helpers.named_refusals), and a test that no device could run is skipped."""

import numpy as np
import pytest

import krn
from krn import Items, Kernel, Vector, atomic, grid, kernel
from krn import types as T
from krn.runtime.api import Device
from tests.helpers.named_refusals import ran

THREADS = 65536
CELLS = 8  # a literal in each kernel: a kernel reads no module-level name


@kernel
def add_to_u32_cells(cells: Vector[T.u32], olds: Vector[T.u32]) -> None:
    i = grid.thread_rank()
    if i < olds.shape[0]:
        olds[i] = atomic.add(cells, i % 8, 1)


@kernel
def add_to_f32_cells(cells: Vector[T.f32], olds: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < olds.shape[0]:
        olds[i] = atomic.add(cells, i % 8, 1.0)


def contend(device: Device, kernel_fn: Kernel, dtype: type[np.generic]) -> tuple[np.ndarray, np.ndarray] | None:
    """The cell counts and old values of the adds on `device`, or None when the device refuses the kernel by name."""
    cells, olds = np.zeros(CELLS, dtype), np.zeros(THREADS, dtype)
    if not ran(device, lambda: kernel_fn[device](cells, olds, launch=Items(THREADS))):
        return None
    return cells, olds


def assert_exact_contention(device: Device, cells: np.ndarray, olds: np.ndarray) -> None:
    per_cell = THREADS // CELLS
    assert (cells == per_cell).all(), f"counts on {device.target.arch}: {cells.tolist()}"
    owner = np.arange(THREADS) % CELLS
    for cell in range(CELLS):
        seen = np.sort(olds[owner == cell])
        np.testing.assert_array_equal(
            seen, np.arange(per_cell, dtype=olds.dtype), err_msg=f"cell {cell} on {device.target.arch}"
        )


def test_u32_adds_from_every_thread_count_exactly_and_return_each_old_value_once_on_every_device() -> None:
    ran_on = []
    for device in krn.devices():
        result = contend(device, add_to_u32_cells, np.uint32)
        if result is None:
            continue
        ran_on.append(device)
        assert_exact_contention(device, *result)
    if not ran_on:
        pytest.skip("every device refuses the u32 contention by name")


def test_f32_adds_from_every_thread_count_exactly_and_return_each_old_value_once_on_every_device() -> None:
    ran_on = []
    for device in krn.devices():
        result = contend(device, add_to_f32_cells, np.float32)
        if result is None:
            continue
        ran_on.append(device)
        assert_exact_contention(device, *result)
    if not ran_on:
        pytest.skip("every device refuses the f32 contention by name")
