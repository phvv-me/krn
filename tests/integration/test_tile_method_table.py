"""The tile methods no test called by name before this file, each on every device `krn.devices()` lists, against NumPy
in float64: `log_softmax` (axis and block forms), its in-place block form, the in-place block form of `softmax`, and
`to_`, whose refusal of any other dtype is named. The other public tile methods are executed by the files that call
them by name (`tests/kernels/tile_method_callers.py`, `reduction_callers.py`, `tile_softmax_callers.py`)."""

import numpy as np
import pytest

import krn
from krn import Matrix, Vector, block, items, kernel
from krn import types as T
from krn.errors import CaptureError, TargetError

ROWS, COLS = 6, 64


@kernel
def tile_log_softmax_row(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 64)
    out[rows, cols] = x[rows, cols].log_softmax(axis=1)


@kernel
def tile_log_softmax_blocks(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 64)
    out[rows, cols] = x[rows, cols].log_softmax[1, 8]()


@kernel
def tensor_softmax_in_place(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 64)
    x[rows, cols].softmax_[1, 8]()


@kernel
def tensor_log_softmax_in_place(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 64)
    x[rows, cols].log_softmax_[1, 8]()


@kernel
def tile_to_own_dtype(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 64)
    out[rows, cols] = x[rows, cols].to_(T.f32)


@kernel
def tile_to_other_dtype(x: Matrix[T.f32], out: Matrix[T.f16]) -> None:
    rows, cols = block.tile(4), slice(0, 64)
    out[rows, cols] = x[rows, cols].to_(T.f16)


@kernel
def tile_sqrt_without_store(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 64)
    tile = x[rows, cols]
    tile.sqrt_()


@kernel
def tile_sqrt_with_store(x: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 64)
    tile = x[rows, cols]
    tile.sqrt_()
    x[rows, cols] = tile


def _log_softmax(x: np.ndarray, axis: int) -> np.ndarray:
    shifted = x - x.max(axis=axis, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=axis, keepdims=True))


def _softmax(x: np.ndarray, axis: int) -> np.ndarray:
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def _input(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-4.0, 4.0, (ROWS, COLS)).astype(np.float32)


def _named_refusal(refusal: TargetError) -> None:
    """A device without warp shuffles refuses these kernels by name: the refusal names the feature and the way out."""
    assert "warp shuffle" in str(refusal) and "Instead:" in str(refusal), str(refusal)


def test_log_softmax_axis_form_matches_numpy_on_every_device() -> None:
    x = _input(11)
    want = _log_softmax(x.astype(np.float64), axis=1)
    ran = 0
    for device in krn.devices():
        out = np.zeros_like(x)
        try:
            tile_log_softmax_row[device](x, out)
        except TargetError as refusal:
            _named_refusal(refusal)
            continue
        ran += 1
        np.testing.assert_allclose(out, want, rtol=1e-5, atol=1e-5, err_msg=f"log_softmax axis on {device}")
    assert ran, "no listed device ran the axis form"


def test_log_softmax_block_form_matches_numpy_on_every_device() -> None:
    x = _input(12)
    want = _log_softmax(x.astype(np.float64).reshape(ROWS, COLS // 8, 8), axis=2).reshape(ROWS, COLS)
    ran = 0
    for device in krn.devices():
        out = np.zeros_like(x)
        try:
            tile_log_softmax_blocks[device](x, out)
        except TargetError as refusal:
            _named_refusal(refusal)
            continue
        ran += 1
        np.testing.assert_allclose(out, want, rtol=1e-5, atol=1e-5, err_msg=f"log_softmax blocks on {device}")
    assert ran, "no listed device ran the block form"


def test_the_in_place_block_forms_write_the_tensor_on_every_device() -> None:
    x = _input(13)
    soft = _softmax(x.astype(np.float64).reshape(ROWS, COLS // 8, 8), axis=2).reshape(ROWS, COLS)
    logs = _log_softmax(x.astype(np.float64).reshape(ROWS, COLS // 8, 8), axis=2).reshape(ROWS, COLS)
    ran = 0
    for device in krn.devices():
        dx = krn.tensor(x.copy(), device=device)
        try:
            tensor_softmax_in_place[device](dx)
        except TargetError as refusal:
            _named_refusal(refusal)
            continue
        ran += 1
        np.testing.assert_allclose(dx.numpy(), soft, rtol=1e-5, atol=1e-7, err_msg=f"softmax_ on {device}")
        dy = krn.tensor(x.copy(), device=device)
        tensor_log_softmax_in_place[device](dy)
        np.testing.assert_allclose(dy.numpy(), logs, rtol=1e-5, atol=1e-5, err_msg=f"log_softmax_ on {device}")
    assert ran, "no listed device ran the in-place forms"


def test_to_keeps_the_own_dtype_and_is_exact_on_every_device() -> None:
    x = _input(14)
    for device in krn.devices():
        out = np.zeros_like(x)
        tile_to_own_dtype[device](x, out)
        np.testing.assert_array_equal(out, x, err_msg=f"to_ on {device}")


def test_to_refuses_another_dtype_by_name_at_capture() -> None:
    with pytest.raises(CaptureError, match="keeps the dtype"):
        tile_to_other_dtype[krn.device()](_input(15), np.zeros((ROWS, COLS), np.float16))


def test_an_in_place_tile_step_changes_the_host_array_only_through_an_explicit_store() -> None:
    """`sqrt_` on a tile is a step on that tile; the host array changes only when the tile is stored back."""
    x = np.abs(_input(16)) + np.float32(0.5)
    for device in krn.devices():
        kept = krn.tensor(x.copy(), device=device)
        tile_sqrt_without_store[device](kept)
        np.testing.assert_array_equal(kept.numpy(), x, err_msg=f"unstored sqrt_ changed the array on {device}")
        stored = krn.tensor(x.copy(), device=device)
        tile_sqrt_with_store[device](stored)
        np.testing.assert_allclose(stored.numpy(), np.sqrt(x), rtol=1e-6, err_msg=f"stored sqrt_ on {device}")


@kernel
def vector_tile_transpose(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i]
    tile = x[0:8].transpose()
    out[0] = tile[0]


def test_transpose_refuses_a_rank_one_tile_by_name_at_capture() -> None:
    """The rank limit of `transpose`: only a rank-2 tile has a transpose, and a rank-1 tile is refused with its rank."""
    x = np.arange(8, dtype=np.float32)
    with pytest.raises(CaptureError, match="needs a rank-2 tile"):
        vector_tile_transpose[krn.device()](x, np.zeros(8, np.float32))
