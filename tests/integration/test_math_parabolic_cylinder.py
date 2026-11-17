"""The parabolic cylinder functions D_v and V_v and their derivatives, pbdv and pbvv, against mpmath at 40
digits (pcfd), on every device `krn.devices()` lists. scipy is not the reference: its pbdv is 4e-2 off at v = 6.3,
x = -6. Measured regions (relative error, scaled by max(|value|, 1)): pbdv float64 -2.5 <= v <= 8 and |x| <= 16
(bound 1e-9, measured 1.9e-10); pbdv float32 0 <= v <= 8 and |x| <= 12 (bound 2e-5, measured 5.6e-6); pbvv float64
|x| <= 16 (bound 1e-12, measured 7e-14); pbvv float32 |x| <= 12 (bound 2e-5, measured 6.7e-6). Outside these regions
the result is NaN. A target without FLOAT64 refuses float64 by name, with its remedy."""

import mpmath as mp
import numpy as np
import pytest

import krn
from krn.errors import TargetError
from krn.facts.targets import Feature
from krn.math import pbdv, pbvv

X64 = np.array([-16.0, -12.0, -8.0, -6.0, -4.0, 0.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 16.0])
X32 = X64[np.abs(X64) <= 12.0]
X5 = np.array([-5.0, -4.0, -1.0, 0.0, 0.7, 1.3, 2.1, 4.0, 5.0])


def _truth_d(v: float, x: float) -> tuple[float, float]:
    with mp.workdps(40):
        vv, xx = mp.mpf(v), mp.mpf(x)
        d = mp.pcfd(vv, xx)
        return float(d), float(xx * d / 2 - mp.pcfd(vv + 1, xx))


def _truth_v(v: float, x: float) -> tuple[float, float]:
    with mp.workdps(40):
        vv, xx = mp.mpf(v), mp.mpf(x)
        denom = mp.gamma(vv + 1) * mp.sin(mp.pi * vv)
        dp = mp.pcfd(vv, xx)
        sp_ = xx * dp / 2 - mp.pcfd(vv + 1, xx)
        dn = mp.pcfd(vv, -xx)
        sn = -xx * dn / 2 - mp.pcfd(vv + 1, -xx)
        value = (mp.cos(mp.pi * vv) * dp - dn) / denom
        slope = (mp.cos(mp.pi * vv) * sp_ + sn) / denom
        return float(value), float(slope)


def _wants(truth, v: float, xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pairs = [truth(v, float(x)) for x in xs]
    return np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])


def _assert_pair(pair, wants, tol: float, label) -> None:
    for got, want in zip(pair, wants, strict=True):
        flat = got.numpy().astype(np.float64)
        assert np.all(np.abs(flat - want) <= tol * np.maximum(np.abs(want), 1.0)), label


@pytest.mark.parametrize("v", (-2.5, -1.0, 0.0, 0.5, 2.0, 4.5, 6.3, 8.0))
def test_pbdv_matches_mpmath_in_float64_on_every_device(v: float) -> None:
    wants = _wants(_truth_d, v, X64)
    for device in krn.devices():
        if Feature.FLOAT64 in device.target.features:
            _assert_pair(pbdv(v, X64, dtype=np.float64, device=device), wants, 1e-9, ("pbdv f64", v))
        else:
            with pytest.raises(TargetError, match="is not available on") as refused:
                pbdv(v, X64, dtype=np.float64, device=device)
            assert "Instead:" in str(refused.value), str(refused.value)


@pytest.mark.parametrize("v", (0.0, 0.5, 2.0, 4.5, 6.0, 8.0))
def test_pbdv_matches_mpmath_in_float32_on_every_device(v: float) -> None:
    wants = _wants(_truth_d, v, X32)
    for device in krn.devices():
        _assert_pair(pbdv(v, X32, dtype=np.float32, device=device), wants, 2e-5, ("pbdv f32", v))


@pytest.mark.parametrize("v", (-2.3, 0.4, 0.5, 2.3, 4.5, 6.3))
def test_pbvv_matches_mpmath_in_float64_on_every_device(v: float) -> None:
    wants = _wants(_truth_v, v, X64)
    for device in krn.devices():
        if Feature.FLOAT64 in device.target.features:
            _assert_pair(pbvv(v, X64, dtype=np.float64, device=device), wants, 1e-12, ("pbvv f64", v))
        else:
            with pytest.raises(TargetError, match="is not available on") as refused:
                pbvv(v, X64, dtype=np.float64, device=device)
            assert "Instead:" in str(refused.value), str(refused.value)


@pytest.mark.parametrize("v", (0.25, 0.5, 1.3, 2.3, 4.5, 6.3, 7.4))
def test_pbvv_matches_mpmath_in_float32_on_every_device(v: float) -> None:
    wants = _wants(_truth_v, v, X32)
    for device in krn.devices():
        _assert_pair(pbvv(v, X32, dtype=np.float32, device=device), wants, 2e-5, ("pbvv f32", v))


@pytest.mark.parametrize(
    ("v", "x", "dtype"),
    (
        (4.5, -17.0, np.float64),
        (9.0, 1.0, np.float64),
        (-3.0, 1.0, np.float64),
        (-1.0, 1.0, np.float32),
        (4.5, 13.0, np.float32),
    ),
)
def test_pbdv_is_nan_outside_the_validated_region(v: float, x: float, dtype: type) -> None:
    for device in krn.devices():
        if dtype is np.float64 and Feature.FLOAT64 not in device.target.features:
            continue
        value, slope = pbdv(v, np.array([x]), dtype=dtype, device=device)
        assert np.isnan(value.numpy()).all() and np.isnan(slope.numpy()).all(), (v, x, dtype)


@pytest.mark.parametrize(
    ("v", "x", "dtype"),
    (
        (2.0, 1.0, np.float64),
        (4.5, 17.0, np.float64),
        (0.3, 13.0, np.float32),
        (2.0, 1.0, np.float32),
    ),
)
def test_pbvv_is_nan_outside_the_validated_region(v: float, x: float, dtype: type) -> None:
    for device in krn.devices():
        if dtype is np.float64 and Feature.FLOAT64 not in device.target.features:
            continue
        value, slope = pbvv(v, np.array([x]), dtype=dtype, device=device)
        assert np.isnan(value.numpy()).all() and np.isnan(slope.numpy()).all(), (v, x, dtype)
