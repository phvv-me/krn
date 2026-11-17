"""Shared-memory races inside a block on every device `krn.devices()` lists. An access to another thread's element of a
block-shared array that no barrier orders after the write it races is refused at capture, naming the buffer and the
barrier to add. The same access with `block.sync()` between the two is admitted, and its result matches NumPy exactly,
since every value it moves is a float32 copy."""

from functools import partial

import numpy as np
import pytest

import krn
from krn import Blocks, Vector, block, grid, kernel, shared_array, thread
from krn import types as T
from krn.errors import CaptureError
from krn.frontend.kernel import Kernel
from tests.helpers.named_refusals import ran

THREADS = 256
BLOCKS = 3
LAUNCH = Blocks(BLOCKS, threads=THREADS)


@kernel
def write_neighbour_unordered(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    scratch = shared_array(T.f32, 256)
    t = thread.index().x
    scratch[t] = x[grid.thread_rank()]
    scratch[(t + 1) % 256] = T.f32(0.0)
    block.sync()
    out[grid.thread_rank()] = scratch[t]


@kernel
def write_neighbour_ordered(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    scratch = shared_array(T.f32, 256)
    t = thread.index().x
    scratch[t] = x[grid.thread_rank()]
    block.sync()
    scratch[(t + 1) % 256] = x[grid.thread_rank()]
    block.sync()
    out[grid.thread_rank()] = scratch[t]


@kernel
def read_neighbour_unordered(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    scratch = shared_array(T.f32, 256)
    t = thread.index().x
    scratch[t] = x[grid.thread_rank()]
    out[grid.thread_rank()] = scratch[(t + 1) % 256]


@kernel
def read_neighbour_ordered(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    scratch = shared_array(T.f32, 256)
    t = thread.index().x
    scratch[t] = x[grid.thread_rank()]
    block.sync()
    out[grid.thread_rank()] = scratch[(t + 1) % 256]


@kernel
def refill_before_neighbour_reads(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    scratch = shared_array(T.f32, 256)
    t = thread.index().x
    scratch[t] = x[grid.thread_rank()]
    block.sync()
    out[grid.thread_rank()] = scratch[(t + 1) % 256]
    scratch[t] = x[grid.thread_rank()] + T.f32(1.0)


@kernel
def refill_after_neighbour_reads(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    scratch = shared_array(T.f32, 256)
    t = thread.index().x
    scratch[t] = x[grid.thread_rank()]
    block.sync()
    out[grid.thread_rank()] = scratch[(t + 1) % 256]
    block.sync()
    scratch[t] = x[grid.thread_rank()] + T.f32(1.0)


REFUSALS = [
    (write_neighbour_unordered, "is written after a write that no barrier orders"),
    (read_neighbour_unordered, "is read after a write that no barrier orders"),
    (refill_before_neighbour_reads, "is refilled before its readers passed a barrier"),
]


def _values() -> np.ndarray:
    return np.random.default_rng(11).standard_normal(BLOCKS * THREADS).astype(np.float32)


@pytest.mark.parametrize(("kernel_fn", "breaks"), REFUSALS, ids=lambda item: getattr(item, "__name__", item))
def test_an_unordered_shared_access_is_refused_at_capture_naming_the_barrier_on_every_device(
    kernel_fn: Kernel[..., None], breaks: str
) -> None:
    x = _values()
    for device in krn.devices():
        with pytest.raises(CaptureError, match=rf"buffer 'scratch' {breaks}; barrier first.*add block\.sync\(\)"):
            kernel_fn[device](x, np.zeros_like(x), launch=LAUNCH)


def test_write_neighbour_ordered_by_a_barrier_is_admitted_and_exact_on_every_device() -> None:
    x = _values()
    want = np.roll(x.reshape(BLOCKS, THREADS), 1, axis=1).reshape(-1)
    for device in krn.devices():
        out = np.zeros_like(x)
        if ran(device, partial(write_neighbour_ordered[device], x, out, launch=LAUNCH)):
            np.testing.assert_array_equal(out, want)


def test_read_neighbour_ordered_by_a_barrier_is_admitted_and_exact_on_every_device() -> None:
    x = _values()
    want = np.roll(x.reshape(BLOCKS, THREADS), -1, axis=1).reshape(-1)
    for device in krn.devices():
        out = np.zeros_like(x)
        if ran(device, partial(read_neighbour_ordered[device], x, out, launch=LAUNCH)):
            np.testing.assert_array_equal(out, want)


def test_refill_after_neighbour_reads_is_admitted_and_exact_on_every_device() -> None:
    x = _values()
    want = np.roll(x.reshape(BLOCKS, THREADS), -1, axis=1).reshape(-1)
    for device in krn.devices():
        out = np.zeros_like(x)
        if ran(device, partial(refill_after_neighbour_reads[device], x, out, launch=LAUNCH)):
            np.testing.assert_array_equal(out, want)
