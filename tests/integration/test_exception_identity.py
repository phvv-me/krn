"""Host delivery of a device exception on every device `krn.devices()` lists: lanes that fail with the same message
arrive as one group whose total counts every lane, and an exception raised in a handler carries the handled one as
its context without a cause.
"""

import numpy as np
import pytest

import krn
from krn import Items, Vector, grid, kernel
from krn import types as T
from krn.errors import KernelErrorGroup


@kernel
def same_message(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        if x[i] < 0.0:
            raise ValueError("negative")
        out[i] = x[i]


@kernel
def rewrap(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        try:
            if x[i] == 0.0:
                raise ValueError("zero")
            out[i] = 1.0
        except ValueError:
            raise RuntimeError("wrapped")  # noqa: B904 the implicit context is the case under test


def test_lanes_failing_with_the_same_message_arrive_as_one_group_counting_every_lane_on_every_device() -> None:
    x = np.array([-1.0, -1.0, -1.0, 2.0], np.float32)
    for device in krn.devices():
        out = krn.zeros(4, dtype=T.f32, device=device)
        with pytest.raises(KernelErrorGroup) as caught:
            same_message[device](krn.tensor(x, device=device), out, launch=Items(4))
            device.sync()
        group = caught.value
        assert group.total_observed == 3 and group.multiplicities == (3,), (device.target.arch, group.multiplicities)
        [member] = group.exceptions
        assert str(member) == "negative"
        assert any(note == "2 other lanes failed identically" for note in member.__notes__), device.target.arch
        np.testing.assert_array_equal(out.numpy(), [0.0, 0.0, 0.0, 2.0], err_msg=device.target.arch)


@pytest.mark.xfail(strict=True, reason="waits for the IL: exception regions (Try) are not built yet")
def test_an_exception_raised_in_a_handler_carries_the_handled_one_as_its_context_on_every_device() -> None:
    x = np.array([2.0, 0.0], np.float32)
    for device in krn.devices():
        out = krn.zeros(2, dtype=T.f32, device=device)
        with pytest.raises(RuntimeError) as caught:
            rewrap[device](krn.tensor(x, device=device), out, launch=Items(2))
            device.sync()
        assert str(caught.value) == "wrapped"
        assert type(caught.value.__context__) is ValueError and str(caught.value.__context__) == "zero"
        assert caught.value.__cause__ is None
        np.testing.assert_array_equal(out.numpy(), [1.0, 0.0], err_msg=device.target.arch)
