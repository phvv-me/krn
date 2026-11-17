"""A transpose is a view over the storage of its tensor on every device `krn.devices()` lists: `x.T` and `x.transpose()`
match NumPy's transpose, a kernel reads the view through its strides, and a write through the view lands in the base."""

from typing import Literal

import numpy as np
import pytest

import krn
from krn import Matrix, items, kernel
from krn import types as T


@kernel
def copy_matrix(x: Matrix[T.f32, Literal[3], Literal[2]], out: Matrix[T.f32, Literal[3], Literal[2]]) -> None:
    for i in items(out.shape[0]):
        out[i, 0] = x[i, 0]
        out[i, 1] = x[i, 1]


def test_the_transpose_matches_numpy_and_a_kernel_reads_it_through_its_strides() -> None:
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    for device in krn.devices():
        view = krn.tensor(a, device=device).T
        assert view.shape == (3, 2)
        np.testing.assert_array_equal(view.numpy(), a.T)
        out = krn.tensor(np.zeros((3, 2), np.float32), device=device)
        copy_matrix(view, out)
        np.testing.assert_array_equal(out.numpy(), a.T)


def test_transpose_with_explicit_axes_matches_numpy() -> None:
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    for device in krn.devices():
        np.testing.assert_array_equal(krn.tensor(a, device=device).transpose(1, 0).numpy(), a.T)


def test_a_write_through_the_transpose_lands_in_the_base_on_every_device() -> None:
    values = np.arange(6, dtype=np.float32).reshape(3, 2) * 10
    for device in krn.devices():
        base = krn.tensor(np.zeros((2, 3), np.float32), device=device)
        copy_matrix(krn.tensor(values, device=device), base.T)
        np.testing.assert_array_equal(base.numpy(), values.T)


def test_axes_that_are_not_a_permutation_are_refused() -> None:
    for device in krn.devices():
        with pytest.raises(ValueError, match="not a permutation"):
            krn.tensor(np.zeros((2, 3), np.float32), device=device).transpose(0, 0)
