"""`Tile.softmax` on every device `krn.devices()` lists, against NumPy in float64: the axis form normalizes each row of
a ragged 6 by 64 matrix, and the block form `softmax[1, 8]()` normalizes each 8 consecutive elements of it. Each output
is a probability vector over its normalized axis, so both sums are one."""

import numpy as np

import krn
from tests.kernels import tile_softmax_callers as callers


def _softmax(x: np.ndarray, axis: int) -> np.ndarray:
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def test_axis_form_matches_numpy_on_every_device() -> None:
    x = np.random.default_rng(7).uniform(-4.0, 4.0, (6, 64)).astype(np.float32)
    want = _softmax(x.astype(np.float64), axis=1)
    for device in krn.devices():
        out = np.zeros_like(x)
        callers.tile_softmax_row[device](x, out)
        np.testing.assert_allclose(out, want, rtol=1e-5, atol=1e-7, err_msg=f"axis softmax on {device}")
        np.testing.assert_allclose(out.sum(axis=1), 1.0, rtol=1e-5, err_msg=f"axis sums on {device}")


def test_block_form_matches_numpy_on_every_device() -> None:
    x = np.random.default_rng(9).uniform(-4.0, 4.0, (6, 64)).astype(np.float32)
    want = _softmax(x.astype(np.float64).reshape(6, 8, 8), axis=2).reshape(6, 64)
    for device in krn.devices():
        out = np.zeros_like(x)
        callers.tile_softmax_blocks[device](x, out)
        np.testing.assert_allclose(out, want, rtol=1e-5, atol=1e-7, err_msg=f"block softmax on {device}")
