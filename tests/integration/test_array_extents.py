"""A literal dimension in an array annotation is an extent the launch checks on the host, on every device
`krn.devices()` lists: an array of that extent runs and matches NumPy, and an array of any other extent on that axis is
refused before any device work, naming the argument, the axis, the declared extent and the shape it has."""

from typing import Literal

import numpy as np
import pytest

import krn
from krn import Matrix, Vector, items, kernel
from krn import types as T


@kernel
def double_four(x: Vector[T.f32, Literal[4]], out: Vector[T.f32, Literal[4]]) -> None:
    for i in items(out.shape[0]):
        out[i] = x[i] * 2


@kernel
def corner(x: Matrix[T.f32, Literal[2], Literal[3]], out: Vector[T.f32, Literal[1]]) -> None:
    for i in items(out.shape[0]):
        out[i] = x[1, 2]


def test_an_array_with_the_declared_extent_runs_on_every_device() -> None:
    x = np.arange(4, dtype=np.float32)
    for device in krn.devices():
        out = krn.tensor(np.zeros(4, np.float32), device=device)
        double_four(krn.tensor(x, device=device), out)
        np.testing.assert_array_equal(out.numpy(), 2 * x)


def test_a_matrix_extent_on_each_axis_is_checked_on_every_device() -> None:
    grid = np.arange(6, dtype=np.float32).reshape(2, 3)
    for device in krn.devices():
        out = krn.tensor(np.zeros(1, np.float32), device=device)
        corner(krn.tensor(grid, device=device), out)
        np.testing.assert_array_equal(out.numpy(), [grid[1, 2]])


def test_an_array_of_another_extent_is_refused_before_launch_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(TypeError, match=r"`x` must have extent 4 on axis 0.*shape is \(5,\)"):
            double_four(
                krn.tensor(np.zeros(5, np.float32), device=device), krn.tensor(np.zeros(4, np.float32), device=device)
            )


def test_a_matrix_with_the_wrong_column_count_is_refused_on_the_column_axis() -> None:
    for device in krn.devices():
        with pytest.raises(TypeError, match=r"`x` must have extent 3 on axis 1.*shape is \(2, 4\)"):
            corner(
                krn.tensor(np.zeros((2, 4), np.float32), device=device),
                krn.tensor(np.zeros(1, np.float32), device=device),
            )


def test_a_host_array_of_another_extent_is_refused_the_same_way() -> None:
    with pytest.raises(TypeError, match="must have extent 4 on axis 0"):
        double_four(np.zeros(3, np.float32), np.zeros(4, np.float32))
