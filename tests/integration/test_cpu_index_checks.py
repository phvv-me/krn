"""The checked lowering of the CPU: an element access whose index lies outside its extent raises IndexError naming the
tensor, the axis, the index and the extent, and the lane stops there, so an unguarded store past the end of an output
never reaches the host heap. The launch raises an exception group of the lanes' errors; a guarded kernel is unchanged,
and a clean launch straight after a failing one is correct. The other devices keep their lowering until their checked
lowering lands (roadmap/01-language/language.md, #bounds), so these cases run on the CPU devices only."""

import numpy as np
import pytest

import krn
from krn import Blocks, Items, Vector, atomic, block, grid, items, kernel, shared_array
from krn import types as T
from krn.runtime.host import Device


@kernel
def unguarded_store(a: Vector[T.f32], b: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    out[i] = a[i] * b[i]


@kernel
def guarded_store(a: Vector[T.f32], b: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < out.shape[0]:
        out[i] = a[i] * b[i]


@kernel
def item_store(a: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = a[i] + 1.0


@kernel
def shifted_read(a: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = a[i + 1]


@kernel
def negative_read(a: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = a[i - 1]


@kernel
def shared_past_the_end(out: Vector[T.i32]) -> None:
    tile = shared_array(T.i32, 4)
    t = grid.thread_rank()
    tile[t] = T.i32(t)
    block.sync()
    out[t] = tile[t]


@kernel
def atomic_past_the_end(out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    atomic.add(out, i, 1)


def _cpu_devices() -> list[Device]:
    found = [device for device in krn.devices() if device.target.vendor == "cpu"]
    if not found:
        pytest.skip("the host CPU is not a listed device here")
    return found


def _failures(error: BaseException) -> list[BaseException]:
    """The lanes' errors of a launch: one error is raised as is, several as an exception group."""
    return list(error.exceptions) if isinstance(error, ExceptionGroup) else [error]


def test_an_unguarded_store_past_the_end_raises_index_error_naming_the_lane_on_every_cpu_device() -> None:
    a = np.array([1.5, -2.0], np.float32)
    for device in _cpu_devices():
        out = np.zeros(2, np.float32)
        with pytest.raises((IndexError, ExceptionGroup)) as caught:
            unguarded_store[device](a, a, out, launch=Items(2))
        first = _failures(caught.value)[0]
        assert isinstance(first, IndexError), first
        assert str(first) == "index 2 is out of bounds for axis 0 of `a` with extent 2", str(first)
        notes = "\n".join(getattr(first, "__notes__", []))
        assert "block 0, thread 2" in notes, notes


def test_a_guarded_store_is_unchanged_and_writes_every_item_on_every_cpu_device() -> None:
    a = np.array([1.5, -2.0, 3.0], np.float32)
    for device in _cpu_devices():
        out = np.zeros(3, np.float32)
        guarded_store[device](a, a, out, launch=Items(3))
        np.testing.assert_array_equal(out, a * a)


def test_an_item_of_its_own_extent_is_in_range_and_a_shifted_read_past_it_raises_on_every_cpu_device() -> None:
    a = np.arange(5, dtype=np.float32)
    for device in _cpu_devices():
        out = np.zeros(5, np.float32)
        item_store[device](a, out, launch=Items(5))
        np.testing.assert_array_equal(out, a + 1.0)
        with pytest.raises((IndexError, ExceptionGroup)) as caught:
            shifted_read[device](a, out)
        failure = _failures(caught.value)[0]
        assert str(failure) == "index 5 is out of bounds for axis 0 of `a` with extent 5", str(failure)


def test_a_negative_index_raises_index_error_and_does_not_wrap_on_every_cpu_device() -> None:
    a = np.arange(4, dtype=np.float32)
    for device in _cpu_devices():
        out = np.zeros(4, np.float32)
        with pytest.raises((IndexError, ExceptionGroup)) as caught:
            negative_read[device](a, out)
        failure = _failures(caught.value)[0]
        assert str(failure) == "index -1 is out of bounds for axis 0 of `a` with extent 4", str(failure)


def test_a_shared_array_index_past_its_extent_raises_index_error_on_every_cpu_device() -> None:
    for device in _cpu_devices():
        out = np.zeros(8, np.int32)
        with pytest.raises((IndexError, ExceptionGroup)) as caught:
            shared_past_the_end[device](out, launch=Blocks(1, threads=8))
        failure = _failures(caught.value)[0]
        assert isinstance(failure, IndexError), failure
        assert "index 4 is out of bounds for axis 0 of `tile` with extent 4" in str(failure), str(failure)


def test_an_atomic_index_past_the_end_raises_index_error_on_every_cpu_device() -> None:
    for device in _cpu_devices():
        out = np.zeros(2, np.int32)
        with pytest.raises((IndexError, ExceptionGroup)) as caught:
            atomic_past_the_end[device](out, launch=Items(4))
        failure = _failures(caught.value)[0]
        assert str(failure) == "index 2 is out of bounds for axis 0 of `out` with extent 2", str(failure)


def test_a_clean_launch_after_an_index_failure_is_correct_on_every_cpu_device() -> None:
    a = np.array([1.5, -2.0], np.float32)
    for device in _cpu_devices():
        with pytest.raises(ExceptionGroup):
            unguarded_store[device](a, a, np.zeros(2, np.float32), launch=Items(2))
        out = np.zeros(2, np.float32)
        guarded_store[device](a, a, out, launch=Items(2))
        np.testing.assert_array_equal(out, a * a)
