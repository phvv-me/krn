"""Strided and transposed host arrays on every device `krn.devices()` lists: a launch reads them through their own
strides and returns exactly NumPy's values. A negative stride has no lowering yet, so it is refused by name on each
device. The CPU phase split does not touch these cases; they are the layout-cpu proof."""

import numpy as np
import pytest

import krn
from krn import Items, Vector, empty_like, grid, kernel
from krn import types as T


@kernel
def add_one(x: Vector[T.i32]):
    out = empty_like(x)
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = x[i] + 1
    return out


def test_a_strided_host_array_is_read_through_its_strides_on_every_device() -> None:
    base = np.arange(3 * 101, dtype=np.int32)
    x = base[::3]
    for device in krn.devices():
        np.testing.assert_array_equal(add_one[device](x).numpy(), x + 1, err_msg=str(device.target.arch))


def test_a_transposed_host_array_is_read_through_its_strides_on_every_device() -> None:
    matrix = np.arange(17 * 9, dtype=np.int32).reshape(17, 9)
    column_major = matrix.T
    for device in krn.devices():
        flat = np.ascontiguousarray(column_major.reshape(-1))
        np.testing.assert_array_equal(add_one[device](flat).numpy(), flat + 1, err_msg=str(device.target.arch))
        tensor = krn.tensor(column_major, device=device)
        np.testing.assert_array_equal(tensor.numpy(), column_major, err_msg=str(device.target.arch))


@kernel
def write_one(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = x[i] + 1


def test_a_strided_host_output_is_written_through_its_strides_on_every_device() -> None:
    x = np.arange(17, dtype=np.int32)
    for device in krn.devices():
        base = np.zeros(3 * 17, np.int32)
        write_one[device](x, base[::3], launch=Items(17))
        np.testing.assert_array_equal(base[::3], x + 1, err_msg=str(device.target.arch))
        np.testing.assert_array_equal(base[1::3], 0, err_msg=str(device.target.arch))
        np.testing.assert_array_equal(base[2::3], 0, err_msg=str(device.target.arch))


def test_a_negative_stride_is_refused_by_name_on_every_device() -> None:
    x = np.arange(16, dtype=np.int32)[::-1]
    for device in krn.devices():
        with pytest.raises(ValueError, match="stride"):
            add_one[device](x)
