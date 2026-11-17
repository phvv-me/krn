"""The error records of a kernel that raises on some lanes, on every device `krn.devices()` lists: the launch raises
the lanes' error with the lane's block and thread named, and equal failures arrive as one group whose total counts
every failing lane; a clean launch straight after it is correct, so the failure leaves no state behind."""

import re

import numpy as np
import pytest

import krn
from krn import Blocks, Items, Vector, configure, empty_like, grid, kernel
from krn import types as T
from krn.errors import KernelErrorGroup


@kernel
def nonnegative(x: Vector[T.f32]) -> Vector[T.f32]:
    out = empty_like(x)
    i = grid.thread_rank()
    if i < x.shape[0]:
        if x[i] < 0.0:
            raise ValueError("negative input")
        out[i] = x[i]
    return out


def _notes(error: BaseException) -> str:
    return "\n".join([str(error), *getattr(error, "__notes__", [])])


def test_a_raise_on_some_lanes_names_a_lane_and_its_block_on_every_device() -> None:
    x = np.array([1, 2, -3, 4, -5], np.float32)
    for device in krn.devices():
        with pytest.raises(KernelErrorGroup) as caught:
            nonnegative[device](x, launch=Items(x.size))
        assert caught.value.total_observed == 2 and caught.value.multiplicities == (2,), device.target.arch
        [member] = caught.value.exceptions
        notes = _notes(member)
        assert str(member) == "negative input", notes
        assert re.search(r"block \d+, thread \d+", notes), notes
        assert "1 other lane failed identically" in notes, notes


def test_a_clean_launch_after_a_failing_one_is_correct_on_every_device() -> None:
    x = np.array([1, 2, -3, 4, -5], np.float32)
    clean = np.array([1, 2, 3], np.float32)
    for device in krn.devices():
        with pytest.raises(KernelErrorGroup):
            nonnegative[device](x, launch=Items(x.size))
        np.testing.assert_array_equal(nonnegative[device](clean).numpy(), clean)


def test_the_failing_lane_names_its_block_and_thread_on_a_two_block_grid_on_every_device() -> None:
    """The one failing lane is at index 5 of eight: block 1 of two blocks of four threads, thread 1 of that block."""
    x = np.array([1, 2, 3, 4, 5, -6, 7, 8], np.float32)
    for device in krn.devices():
        with pytest.raises(ValueError, match="negative input") as caught:
            nonnegative[device](x, launch=Blocks(2, threads=4))
        notes = _notes(caught.value)
        assert "block 1, thread 1" in notes, notes
        assert "other lane" not in notes, notes


def test_failures_beyond_the_capacity_are_counted_as_lost_on_every_device() -> None:
    """With `errors.capacity` below the failure count, the launch raises a group of the first failure and one
    DiagnosticsLostError that counts the records that did not fit: observed minus capacity."""
    x = -np.ones(64, np.float32)
    for device in krn.devices():
        with configure(**{"errors.capacity": 8}), pytest.raises(ExceptionGroup) as caught:
            nonnegative[device](x, launch=Items(x.size))
        lost = [str(member) for member in caught.value.exceptions if "more failures were not recorded" in str(member)]
        assert lost == ["56 more failures were not recorded (errors.capacity=8)"], (device, lost)
