"""A mean whose reduced axis is empty on the arguments raises ZeroDivisionError before launch on every device
`krn.devices()` lists, and leaves the output untouched. A reduced axis with elements gives the mean, and an input with
no rows has no logical row to evaluate, so nothing is raised. The reference is NumPy's mean over the same values."""

import numpy as np
import pytest

import krn
from krn import Matrix, Vector, block, kernel
from krn import types as T


@kernel
def mean_row16(x: Matrix[T.f32], out: Vector[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 16)
    out[rows] = x[rows, cols].ein("a [b] -> a", op="mean")


def test_a_mean_over_an_empty_reduced_axis_raises_before_launch_on_every_device() -> None:
    for device in krn.devices():
        out = krn.tensor(np.full(5, -7, np.float32), device=device)
        with pytest.raises(ZeroDivisionError, match=r"over an empty axis: x\.shape\[1\] is 0"):
            mean_row16[device](krn.tensor(np.zeros((5, 0), np.float32), device=device), out)
        np.testing.assert_array_equal(out.numpy(), np.full(5, -7, np.float32), err_msg=str(device.target.arch))


def test_a_reduced_axis_with_elements_gives_the_mean_and_no_logical_row_raises_on_every_device() -> None:
    x = np.arange(55, dtype=np.float32).reshape(5, 11)
    for device in krn.devices():
        out = krn.tensor(np.full(5, -7, np.float32), device=device)
        mean_row16[device](krn.tensor(x, device=device), out)
        np.testing.assert_allclose(out.numpy(), x.mean(axis=1), rtol=1e-6, err_msg=str(device.target.arch))

        out = krn.tensor(np.full(5, -7, np.float32), device=device)
        mean_row16[device](krn.tensor(np.zeros((0, 7), np.float32), device=device), out)
        np.testing.assert_array_equal(out.numpy(), np.full(5, -7, np.float32), err_msg=str(device.target.arch))
