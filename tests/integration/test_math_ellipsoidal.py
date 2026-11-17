"""The ellipsoidal harmonics ellip_harm, ellip_harm_2 and ellip_normal against scipy.special on every device
`krn.devices()` lists (mpmath has no Lamé functions in this installation, so scipy is the independent reference), the
closed forms
E^1_1(s) = s and gamma^1_1 = 160 pi / 3, gamma^2_1 = 20 pi, and NaN outside the validated region (module docstring). A
target without FLOAT64 refuses float64 by name, with its remedy."""

import numpy as np
import pytest
import scipy.special as sp

import krn
from krn.errors import TargetError
from krn.facts.targets import Feature
from krn.math import ellip_harm, ellip_harm_2, ellip_normal

HARM_SHAPES = ((5.0, 8.0), (1.5, 7.0), (1.0, 1.01), (1.0, 2.0), (0.5, 5.0), (1.0, 10.0), (0.01, 100.0))
NORMAL_SHAPES = ((5.0, 8.0), (1.5, 7.0), (1.0, 2.0), (0.5, 5.0), (1.0, 10.0), (1.0, 1.5))


def _harm_cases(n: int, p: int):
    h2, k2, s, want, scale = [], [], [], [], []
    for h2_value, k2_value in HARM_SHAPES:
        for factor in (0.5, 2.5, 10.0 if k2_value < 100 else 50.0):
            point = factor * k2_value**0.5
            h2.append(h2_value)
            k2.append(k2_value)
            s.append(point)
            want.append(sp.ellip_harm(h2_value, k2_value, n, p, point))
            scale.append(max(k2_value**0.5, point) ** n)
    return (np.array(h2), np.array(k2), np.array(s)), np.array(want), np.array(scale)


def _harm2_cases(n: int, p: int):
    h2, k2, s, want = [], [], [], []
    for h2_value, k2_value in HARM_SHAPES:
        for factor in (1.02, 1.5, 10.0 if k2_value < 100 else 50.0):
            h2.append(h2_value)
            k2.append(k2_value)
            s.append(factor * k2_value**0.5)
            want.append(sp.ellip_harm_2(h2_value, k2_value, n, p, factor * k2_value**0.5))
    return (np.array(h2), np.array(k2), np.array(s)), np.array(want)


def _normal_cases(n: int, p: int):
    h2 = np.array([shape[0] for shape in NORMAL_SHAPES])
    k2 = np.array([shape[1] for shape in NORMAL_SHAPES])
    want = np.array([sp.ellip_normal(h2_value, k2_value, n, p) for h2_value, k2_value in NORMAL_SHAPES])
    return (h2, k2), want


@pytest.mark.parametrize("n", (0, 1, 2, 3, 5, 8, 12, 17))
def test_ellip_harm_matches_scipy_in_float64_on_every_device(n: int) -> None:
    for p in range(1, 2 * n + 2):
        (h2, k2, s), want, scale = _harm_cases(n, p)
        for device in krn.devices():
            if Feature.FLOAT64 in device.target.features:
                got = ellip_harm(h2, k2, n, p, s, dtype=np.float64, device=device).numpy()
                assert np.all(np.abs(got - want) <= 1e-12 * scale), (n, p, device.alias)
            else:
                with pytest.raises(TargetError, match="is not available on") as refused:
                    ellip_harm(h2, k2, n, p, s, dtype=np.float64, device=device)
                assert "Instead:" in str(refused.value), str(refused.value)


@pytest.mark.parametrize("n", (0, 1, 2, 5, 8))
def test_ellip_harm_matches_scipy_in_float32_on_every_device(n: int) -> None:
    for p in range(1, 2 * n + 2):
        (h2, k2, s), want, scale = _harm_cases(n, p)
        for device in krn.devices():
            got = ellip_harm(h2, k2, n, p, s, dtype=np.float32, device=device).numpy().astype(np.float64)
            assert np.all(np.abs(got - want) <= 1e-6 * scale), (n, p, device.alias)


@pytest.mark.parametrize("n", (0, 1, 2, 5, 8))
def test_ellip_harm_2_matches_scipy_in_float64_on_every_device(n: int) -> None:
    for p in range(1, 2 * n + 2):
        (h2, k2, s), want = _harm2_cases(n, p)
        for device in krn.devices():
            if Feature.FLOAT64 in device.target.features:
                got = ellip_harm_2(h2, k2, n, p, s, dtype=np.float64, device=device).numpy()
                assert np.all(np.abs(got - want) <= 1e-9 * np.abs(want)), (n, p, device.alias)
            else:
                with pytest.raises(TargetError, match="is not available on") as refused:
                    ellip_harm_2(h2, k2, n, p, s, dtype=np.float64, device=device)
                assert "Instead:" in str(refused.value), str(refused.value)


@pytest.mark.parametrize("n", (0, 2, 4, 6))
def test_ellip_harm_2_matches_scipy_in_float32_on_every_device(n: int) -> None:
    for p in range(1, 2 * n + 2):
        (h2, k2, s), want = _harm2_cases(n, p)
        for device in krn.devices():
            got = ellip_harm_2(h2, k2, n, p, s, dtype=np.float32, device=device).numpy().astype(np.float64)
            assert np.all(np.abs(got - want) <= 1e-4 * np.abs(want)), (n, p, device.alias)


@pytest.mark.parametrize("n", (0, 1, 2, 5, 8))
def test_ellip_normal_matches_scipy_in_float64_on_every_device(n: int) -> None:
    for p in range(1, 2 * n + 2):
        (h2, k2), want = _normal_cases(n, p)
        for device in krn.devices():
            if Feature.FLOAT64 in device.target.features:
                got = ellip_normal(h2, k2, n, p, dtype=np.float64, device=device).numpy()
                assert np.all(np.abs(got - want) <= 1e-12 * np.abs(want)), (n, p, device.alias)
            else:
                with pytest.raises(TargetError, match="is not available on") as refused:
                    ellip_normal(h2, k2, n, p, dtype=np.float64, device=device)
                assert "Instead:" in str(refused.value), str(refused.value)


@pytest.mark.parametrize("n", (0, 1, 3, 5))
def test_ellip_normal_matches_scipy_in_float32_on_every_device(n: int) -> None:
    for p in range(1, 2 * n + 2):
        (h2, k2), want = _normal_cases(n, p)
        for device in krn.devices():
            got = ellip_normal(h2, k2, n, p, dtype=np.float32, device=device).numpy().astype(np.float64)
            assert np.all(np.abs(got - want) <= 1e-5 * np.abs(want)), (n, p, device.alias)


def test_degree_one_has_the_closed_forms_in_float64() -> None:
    s = np.array([0.5, 2.5, 10.0])
    for device in krn.devices():
        if Feature.FLOAT64 not in device.target.features:
            continue
        harm = ellip_harm(5.0, 8.0, 1, 1, s, dtype=np.float64, device=device).numpy()
        assert np.allclose(harm, s, rtol=1e-14, atol=0.0), device.alias
        gamma_k = ellip_normal(5.0, 8.0, 1, 1, dtype=np.float64, device=device).numpy()
        gamma_l = ellip_normal(5.0, 8.0, 1, 2, dtype=np.float64, device=device).numpy()
        assert np.allclose(gamma_k, 160.0 * np.pi / 3.0, rtol=1e-12, atol=0.0), device.alias
        assert np.allclose(gamma_l, 20.0 * np.pi, rtol=1e-12, atol=0.0), device.alias


@pytest.mark.parametrize(
    ("call", "args"),
    (
        (ellip_harm, (8.0, 5.0, 3, 1, np.array([2.5]))),
        (ellip_harm, (5.0, 8.0, 18, 1, np.array([2.5]))),
        (ellip_harm, (5.0, 8.0, 2, 6, np.array([2.5]))),
        (ellip_harm_2, (5.0, 8.0, 2, 1, np.array([1.0]))),
        (ellip_normal, (1.0, 20.0, 2, 1)),
        (ellip_normal, (2.0, 2.5, 2, 1)),
    ),
)
def test_outside_the_validated_region_is_nan(call, args) -> None:
    for device in krn.devices():
        if Feature.FLOAT64 not in device.target.features:
            continue
        got = call(*args, dtype=np.float64, device=device).numpy()
        assert np.isnan(got).all(), (call.__name__, args[:4], device.alias)
