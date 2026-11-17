"""Elementwise `ein` on tiles, in a kernel, on every device `krn.devices()` lists, against NumPy: add, subtract and
multiply of two ragged rank-2 tiles whose axes are named alike, a second tile stored in the other axis order
(transposed by view), and a broadcast refused by name at capture. The host form is in test_ein.py."""

import numpy as np
import pytest

import krn
from krn import Matrix, Tiles, block, kernel
from krn import types as T
from krn.errors import CaptureError

VALUES = np.arange(1, 31, dtype=np.float32).reshape(5, 6)
OTHER = (np.arange(31, 61, dtype=np.float32).reshape(5, 6) * 0.5).astype(np.float32)


@kernel
def tile_add(a: Matrix[T.f32], b: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 8)
    out[rows, cols] = a[rows, cols].ein("m n, m n -> m n", b[rows, cols], op="add")


@kernel
def tile_subtract(a: Matrix[T.f32], b: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 8)
    out[rows, cols] = a[rows, cols].ein("m n, m n -> m n", b[rows, cols], op="subtract")


@kernel
def tile_multiply_by_transposed(a: Matrix[T.f32], b_t: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 8)
    out[rows, cols] = a[rows, cols].ein("m n, n m -> m n", b_t[cols, rows], op="multiply")


@kernel
def tile_broadcast(a: Matrix[T.f32], b: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 8)
    out[rows, cols] = a[rows, cols].ein("m n, m k -> m n", b[rows, cols], op="add")


def test_tile_add_subtract_and_multiply_match_numpy_on_every_device() -> None:
    a, b = VALUES.astype(np.float64), OTHER.astype(np.float64)
    for device in krn.devices():
        for label, fn, want in (("add", tile_add, a + b), ("subtract", tile_subtract, a - b)):
            out = np.zeros((5, 6), np.float32)
            fn[device](VALUES, OTHER, out, launch=Tiles(out.shape, (4, 8)))
            np.testing.assert_allclose(out, want, rtol=1e-6, atol=1e-6, err_msg=f"{label} on {device}")


def test_a_transposed_tile_operand_is_aligned_by_view_on_every_device() -> None:
    stored = np.ascontiguousarray(OTHER.T)  # (6, 5): stored[n, m] is OTHER[m, n]
    want = VALUES.astype(np.float64) * OTHER.astype(np.float64)
    for device in krn.devices():
        out = np.zeros((5, 6), np.float32)
        tile_multiply_by_transposed[device](VALUES, stored, out, launch=Tiles(out.shape, (4, 8)))
        np.testing.assert_allclose(out, want, rtol=1e-6, atol=1e-6, err_msg=str(device))


def test_a_broadcast_tile_is_refused_by_name_at_capture_on_every_device() -> None:
    for device in krn.devices():
        out = np.zeros((5, 6), np.float32)
        with pytest.raises(CaptureError, match=r"would broadcast"):
            tile_broadcast[device](VALUES, OTHER, out, launch=Tiles(out.shape, (4, 8)))


def test_host_add_matches_numpy_on_every_device() -> None:
    for device in krn.devices():
        x, y = krn.tensor(VALUES, device=device), krn.tensor(OTHER, device=device)
        np.testing.assert_allclose(
            krn.ein("m n, m n -> m n", x, y, op="add").numpy(),
            VALUES.astype(np.float64) + OTHER.astype(np.float64),
            rtol=1e-6,
            atol=1e-6,
            err_msg=str(device),
        )
