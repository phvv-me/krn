"""`copy()` makes a dense device tensor that owns its storage on every device `krn.devices()` lists: a copy of a
transposed view matches NumPy's copy and has its strides, a ragged matrix and a vector match NumPy, a write to the copy
leaves the base unchanged, and a rank no copy kernel covers is refused by name."""

from typing import Literal

import numpy as np
import pytest

import krn
from krn import Matrix, items, kernel
from krn import types as T


@kernel
def store_matrix(x: Matrix[T.f32, Literal[3], Literal[2]], out: Matrix[T.f32, Literal[3], Literal[2]]) -> None:
    for i in items(out.shape[0]):
        out[i, 0] = x[i, 0]
        out[i, 1] = x[i, 1]


def test_a_copy_of_a_transpose_matches_numpy_in_dense_storage_on_every_device() -> None:
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    for device in krn.devices():
        copied = krn.tensor(a, device=device).T.copy()
        assert copied.shape == (3, 2)
        np.testing.assert_array_equal(copied.numpy(), a.T)
        assert copied.numpy().strides == np.ascontiguousarray(a.T).strides


def test_a_write_to_the_copy_leaves_the_base_and_its_view_unchanged_on_every_device() -> None:
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    for device in krn.devices():
        base = krn.tensor(a, device=device)
        copied = base.T.copy()
        store_matrix(krn.tensor(-a.T, device=device), copied)
        np.testing.assert_array_equal(base.numpy(), a)
        np.testing.assert_array_equal(copied.numpy(), -a.T)


def test_a_ragged_matrix_and_a_vector_copy_match_numpy_on_every_device() -> None:
    rng = np.random.default_rng(0)  # seed 0
    matrix = rng.standard_normal((19, 13)).astype(np.float32)  # ragged against 16 by 16 tiles
    vector = rng.standard_normal(37).astype(np.float32)
    for device in krn.devices():
        np.testing.assert_array_equal(krn.tensor(matrix, device=device).copy().numpy(), matrix)
        np.testing.assert_array_equal(krn.tensor(vector, device=device).copy().numpy(), vector)


def test_a_rank_no_copy_kernel_covers_is_refused_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(TypeError, match="a vector or a matrix, and this tensor has rank 3"):
            krn.tensor(np.zeros((2, 2, 2), np.float32), device=device).copy()
