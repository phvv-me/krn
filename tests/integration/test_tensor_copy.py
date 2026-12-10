from typing import Literal

import ml_dtypes
import numpy as np
import pytest

import krn
from krn import Matrix, block, items, kernel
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
    rng = np.random.default_rng(0)
    matrix = rng.standard_normal((19, 13)).astype(np.float32)
    vector = rng.standard_normal(37).astype(np.float32)
    for device in krn.devices():
        np.testing.assert_array_equal(krn.tensor(matrix, device=device).copy().numpy(), matrix)
        np.testing.assert_array_equal(krn.tensor(vector, device=device).copy().numpy(), vector)


def test_a_rank_no_copy_kernel_covers_is_refused_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(TypeError, match="a vector or a matrix, and this tensor has rank 3"):
            krn.tensor(np.zeros((2, 2, 2), np.float32), device=device).copy()


@kernel
def copy_tile[E: T.Scalar](x: Matrix[E], out: Matrix[E], height: int, width: int) -> None:
    rows, cols = block.tile(height, width)
    out[rows, cols] = x[rows, cols]


COPIED = {"u8": np.uint8, "e4m3": ml_dtypes.float8_e4m3fn, "f16": np.float16, "f32": np.float32, "i32": np.int32}


@pytest.mark.parametrize("name", COPIED)
@pytest.mark.parametrize("shape", [(70, 100), (129, 300), (64, 64), (5, 3)], ids=["ragged", "wide", "whole", "tiny"])
def test_a_copy_of_a_transposed_matrix_matches_numpy_for_every_element_type_and_edge(
    name: str, shape: tuple[int, int]
) -> None:
    host = np.random.default_rng(4).integers(-100, 100, size=shape).astype(COPIED[name])
    for device in krn.devices():
        np.testing.assert_array_equal(krn.tensor(host, device=device).T.copy().numpy(), host.T)


def test_a_tile_read_from_a_transposed_matrix_is_staged_in_shared_memory_where_a_block_has_lanes() -> None:
    """The lanes of a block write whole lines of the result, so the tile is read along the source's own axis into a
    stage and out of it along the other: where the device has lanes that coalesce, `explain()` names it, and the copy
    is exact."""
    host = np.random.default_rng(5).integers(-100, 100, size=(96, 160)).astype(np.float32)
    for device in krn.devices():
        with device:
            view, out = krn.tensor(host, device=device).T, krn.tensor(np.zeros(host.T.shape, np.float32), device=device)
            copy_tile(view, out, 32, 32)
            np.testing.assert_array_equal(out.numpy(), host.T)
            said = [what for _, what, _ in copy_tile.explain(view, out, 32, 32).decisions if "read along" in what]
            assert bool(said) == (device.target.warp_size > 1), (device.target.arch, said)
