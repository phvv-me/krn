"""`krn.linalg.tril_half_diagonal` on every device `krn.devices()` lists, against NumPy in float64: square tiles of
sizes 1, 2, 3, 7, 13 and 31 (none a power of two except 2), a rectangular tile both ways, and values at the edges of
float32. The result is the lower triangle with the diagonal halved and the strict upper triangle exactly zero; halving
is exact, so every comparison is exact."""

import numpy as np

import krn
from tests.kernels import linalg_callers as callers


def reference(a: np.ndarray) -> np.ndarray:
    """The lower triangle of `a` in float64, with its diagonal halved, for a square or a rectangular matrix."""
    want = np.tril(a.astype(np.float64), -1)
    diagonal = np.arange(min(a.shape))
    want[diagonal, diagonal] = 0.5 * a[diagonal, diagonal]
    return want


def test_square_tiles_match_numpy_on_every_device() -> None:
    rng = np.random.default_rng(0)
    for n in (1, 2, 3, 7, 13, 31):
        a = rng.standard_normal((n, n)).astype(np.float32)
        for device in krn.devices():
            out = np.full(a.shape, np.nan, np.float32)
            callers.halve_lower[device](a, out, n, n)
            np.testing.assert_array_equal(out, reference(a), err_msg=f"{n}x{n} tile on {device}")


def test_rectangular_tiles_match_numpy_on_every_device() -> None:
    rng = np.random.default_rng(1)
    for height, width in ((3, 5), (5, 3)):
        a = rng.standard_normal((height, width)).astype(np.float32)
        for device in krn.devices():
            out = np.full(a.shape, np.nan, np.float32)
            callers.halve_lower[device](a, out, height, width)
            np.testing.assert_array_equal(out, reference(a), err_msg=f"{height}x{width} tile on {device}")


def test_edge_values_match_numpy_on_every_device() -> None:
    a = np.array([[3.0e38, -0.0, 0.0], [-1.0e30, -2.5, 1.0e-3], [7.0, 0.0, -3.0e38]], np.float32)
    for device in krn.devices():
        out = np.full(a.shape, np.nan, np.float32)
        callers.halve_lower[device](a, out, 3, 3)
        np.testing.assert_array_equal(out, reference(a), err_msg=f"edge values on {device}")
        assert np.all(out[np.triu_indices(3, 1)] == 0.0), f"strict upper triangle is not zero on {device}"
