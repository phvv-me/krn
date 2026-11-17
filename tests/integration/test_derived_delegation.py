"""The Tile and Tensor methods that lower to an operation match NumPy on every device `krn.devices()` lists: a tile
method, a whole-Tensor method in place, and a reduction property."""

import numpy as np

import krn
from tests.kernels import derived_delegation_callers as callers


def _matrix(low: float, high: float) -> np.ndarray:
    return np.random.default_rng(7).uniform(low, high, (5, 250)).astype(np.float32)


def test_a_tile_method_matches_numpy_on_every_device() -> None:
    x = _matrix(-3.0, 3.0)
    want = np.exp(x.astype(np.float64)).astype(np.float32)
    for device in krn.devices():
        out = np.zeros_like(x)
        callers.tile_exp[device](x, out)
        np.testing.assert_allclose(out, want, rtol=1e-5, atol=1e-6, err_msg=f"tile exp on {device}")


def test_a_whole_tensor_method_in_place_matches_numpy_on_every_device() -> None:
    x = _matrix(-3.0, 3.0)
    want = np.exp(x.astype(np.float64)).astype(np.float32)
    for device in krn.devices():
        stored = x.copy()
        callers.tensor_exp_[device](stored)
        np.testing.assert_allclose(stored, want, rtol=1e-5, atol=1e-6, err_msg=f"tensor exp_ on {device}")


def test_a_reduction_property_matches_numpy_on_every_device() -> None:
    x = _matrix(-1.0, 1.0)
    want = x.astype(np.float64).sum(axis=1, keepdims=True)
    for device in krn.devices():
        out = np.zeros((5, 1), np.float32)
        callers.tile_sum[device](x, out)
        np.testing.assert_allclose(out, want, rtol=1e-4, atol=1e-5, err_msg=f"tile sum on {device}")
