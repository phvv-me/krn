"""The edges of `Tile.softmax` on every device `krn.devices()` lists, as its docstring states them: a float16 tile folds
in f32 and returns float16, a -inf score beside a finite one weighs 0, a row with a NaN raises ValueError, and a row
whose every score is -inf raises ZeroDivisionError."""

import numpy as np
import pytest

import krn
from krn import Matrix, block, kernel
from krn import types as T


@kernel
def softmax_f32(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 64)
    out[rows, cols] = x[rows, cols].softmax(axis=1)


@kernel
def softmax_f16(x: Matrix[T.f16], out: Matrix[T.f16]) -> None:
    rows, cols = block.tile(4), slice(0, 64)
    out[rows, cols] = x[rows, cols].softmax(axis=1)


def _softmax(x: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def test_a_float16_tile_folds_in_f32_and_returns_float16_on_every_device() -> None:
    x = np.random.default_rng(11).uniform(-4.0, 4.0, (4, 64)).astype(np.float16)
    want = _softmax(x.astype(np.float64))
    for device in krn.devices():
        out = np.zeros_like(x)
        softmax_f16[device](x, out)
        assert out.dtype == np.float16, str(device)
        np.testing.assert_allclose(out.astype(np.float64), want, rtol=2e-3, atol=1e-3, err_msg=str(device))


def test_a_negative_infinity_score_beside_finite_ones_weighs_zero_on_every_device() -> None:
    x = np.random.default_rng(12).uniform(-4.0, 4.0, (4, 64)).astype(np.float32)
    x[0, [3, 40]] = -np.inf
    want = _softmax(x.astype(np.float64))
    assert want[0, 3] == 0.0 and want[0, 40] == 0.0
    for device in krn.devices():
        out = np.zeros_like(x)
        softmax_f32[device](x, out)
        np.testing.assert_allclose(out, want, rtol=1e-5, atol=1e-7, err_msg=str(device))
        assert out[0, 3] == 0.0 and out[0, 40] == 0.0, str(device)


def test_a_row_with_a_nan_raises_value_error_on_every_device() -> None:
    x = np.random.default_rng(13).uniform(-4.0, 4.0, (4, 64)).astype(np.float32)
    x[2, 5] = np.nan
    for device in krn.devices():
        out = np.zeros_like(x)
        with pytest.raises(ValueError):
            softmax_f32[device](x, out)
            device.sync()


def test_a_row_of_negative_infinities_raises_zero_division_on_every_device() -> None:
    x = np.random.default_rng(14).uniform(-4.0, 4.0, (4, 64)).astype(np.float32)
    x[1, :] = -np.inf
    for device in krn.devices():
        out = np.zeros_like(x)
        with pytest.raises(ZeroDivisionError):
            softmax_f32[device](x, out)
            device.sync()
