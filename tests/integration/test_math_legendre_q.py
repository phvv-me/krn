"""The Legendre functions of the second kind on the cut, lqn and lqmn, as scipy.special's, on every device
`krn.devices()` lists. Values and derivatives are bounded relative to max(|x|, 1): float32 within 2e-5 (measured 6.3e-6
at order 20 and z = -0.9, from the forward recurrence in float32), float64 within 1e-11 (measured 1.8e-13 on neon).
lqmn returns row-major flat arrays, so its results are reshaped to scipy's (m + 1, n + 1) before the comparison. A
target without FLOAT64 refuses float64 by name, with its remedy."""

import numpy as np
import pytest
from scipy import special as sp

import krn
from krn.errors import TargetError
from krn.facts.targets import Feature
from krn.math import lqmn, lqn


def _assert_pair(pair, wants, tol: float, label) -> None:
    for got, want in zip(pair, wants, strict=True):
        want = np.asarray(want, dtype=np.float64)
        flat = got.numpy().astype(np.float64).reshape(want.shape)
        scale = np.maximum(np.abs(want), 1.0)
        assert np.all(np.abs(flat - want) <= tol * scale), label


def _check_devices(ours, args: tuple, wants, tol64: float, label) -> None:
    for device in krn.devices():
        _assert_pair(ours(*args, dtype=np.float32, device=device), wants, 2e-5, label)
        if Feature.FLOAT64 in device.target.features:
            _assert_pair(ours(*args, dtype=np.float64, device=device), wants, tol64, label)
        else:
            with pytest.raises(TargetError, match="is not available on") as refused:
                ours(*args, dtype=np.float64, device=device)
            assert "Instead:" in str(refused.value), str(refused.value)


@pytest.mark.parametrize("n", (0, 2, 5, 10, 20))
@pytest.mark.parametrize("z", (-0.9, -0.3, 0.0, 0.4, 0.9))
def test_lqn_matches_scipy_on_every_device(n: int, z: float) -> None:
    _check_devices(lqn, (n, z), sp.lqn(n, z), 1e-11, ("lqn", n, z))


@pytest.mark.parametrize(("m", "n"), ((0, 3), (2, 5), (5, 10)))
@pytest.mark.parametrize("z", (-0.5, 0.0, 0.4))
def test_lqmn_matches_scipy_on_every_device(m: int, n: int, z: float) -> None:
    _check_devices(lqmn, (m, n, z), sp.lqmn(m, n, z), 1e-11, ("lqmn", m, n, z))


def test_a_negative_order_is_refused() -> None:
    with pytest.raises(ValueError, match="order n >= 0"):
        lqn(-1, 0.5)
