"""The Mathieu characteristic values a_m and b_m, and the periodic functions cem and sem, as scipy.special's, on every
device `krn.devices()` lists. scipy is the independent reference (mpmath has no Mathieu functions in this installation;
the characteristic values also agree with a 30-digit eigenvalue computation of the matrix, checked in development).
Validated regions: float64 characteristic values for q <= 80 and index n <= 10 (bound 1e-13, measured 4e-16); float64
cem and sem for m <= 10 and 0.1 <= q <= 20 (bound 1e-11, measured 7e-13 at worst). float32: characteristic values for
m <= 8 and q <= 80 (bound 2e-6, measured 1.6e-7); cem for m <= 8 and 1 <= q <= 20 (bound 2e-5, measured 6e-6). Outside
these regions the result is NaN. A target without FLOAT64 refuses float64 by name, with its remedy."""

import numpy as np
import pytest
from scipy import special as sp

import krn
from krn.errors import TargetError
from krn.facts.targets import Feature
from krn.math import mathieu_a, mathieu_b, mathieu_cem, mathieu_sem

QS = np.array([0.1, 1.0, 3.0, 5.0, 10.0, 20.0, 40.0, 80.0])
XS_DEG = np.array([0.0, 17.0, 45.0, 90.0, 133.0, 200.0])


def _assert_close(got, want, tol: float, label) -> None:
    want = np.asarray(want, dtype=np.float64)
    assert np.all(np.abs(got - want) <= tol * np.maximum(np.abs(want), 1.0)), label


def _check_char(ours, reference, m: int, tol: float) -> None:
    for device in krn.devices():
        if Feature.FLOAT64 in device.target.features:
            got = ours(m, QS, dtype=np.float64, device=device).numpy().astype(np.float64)
            _assert_close(got, reference(m, QS), tol, (ours.__name__, m))
        else:
            with pytest.raises(TargetError, match="is not available on") as refused:
                ours(m, QS, dtype=np.float64, device=device)
            assert "Instead:" in str(refused.value), str(refused.value)


@pytest.mark.parametrize("m", (0, 1, 2, 3, 5, 8, 20))
def test_characteristic_value_a_matches_scipy_on_every_device(m: int) -> None:
    _check_char(mathieu_a, sp.mathieu_a, m, 1e-13)


@pytest.mark.parametrize("m", (1, 2, 3, 4, 6, 9))
def test_characteristic_value_b_matches_scipy_on_every_device(m: int) -> None:
    _check_char(mathieu_b, sp.mathieu_b, m, 1e-13)


def _check_periodic(ours, reference, m: int, q: float) -> None:
    want_y, want_p = reference(m, q, XS_DEG)
    for device in krn.devices():
        if Feature.FLOAT64 in device.target.features:
            y, p = ours(m, q, XS_DEG, dtype=np.float64, device=device)
            _assert_close(y.numpy().astype(np.float64), want_y, 1e-11, (ours.__name__, m, q))
            _assert_close(p.numpy().astype(np.float64), want_p, 1e-11, (ours.__name__, m, q, "derivative"))
        else:
            with pytest.raises(TargetError, match="is not available on") as refused:
                ours(m, q, XS_DEG, dtype=np.float64, device=device)
            assert "Instead:" in str(refused.value), str(refused.value)


@pytest.mark.parametrize(("m", "q"), ((0, 0.1), (0, 5.0), (1, 1.0), (2, 1.0), (3, 2.0), (5, 0.1), (8, 5.0), (10, 20.0)))
def test_cem_matches_scipy_on_every_device(m: int, q: float) -> None:
    _check_periodic(mathieu_cem, sp.mathieu_cem, m, q)


@pytest.mark.parametrize(("m", "q"), ((1, 0.1), (2, 1.0), (3, 2.0), (4, 5.0), (6, 20.0), (9, 1.0), (10, 5.0)))
def test_sem_matches_scipy_on_every_device(m: int, q: float) -> None:
    _check_periodic(mathieu_sem, sp.mathieu_sem, m, q)


@pytest.mark.parametrize("m", (0, 3, 8))
def test_characteristic_value_a_in_float32_on_every_device(m: int) -> None:
    q32 = np.array([0.1, 1.0, 5.0, 20.0, 80.0])
    want = sp.mathieu_a(m, q32)
    for device in krn.devices():
        got = mathieu_a(m, q32, dtype=np.float32, device=device).numpy().astype(np.float64)
        _assert_close(got, want, 2e-6, ("f32 char", m))


@pytest.mark.parametrize(("m", "q"), ((2, 1.0), (5, 5.0), (8, 20.0)))
def test_cem_in_float32_on_every_device(m: int, q: float) -> None:
    want_y, want_p = sp.mathieu_cem(m, q, XS_DEG)
    for device in krn.devices():
        y, p = mathieu_cem(m, q, XS_DEG, dtype=np.float32, device=device)
        _assert_close(y.numpy().astype(np.float64), want_y, 2e-5, ("f32 cem", m, q))
        _assert_close(p.numpy().astype(np.float64), want_p, 2e-5, ("f32 cem derivative", m, q))


@pytest.mark.parametrize(("call", "args"), ((mathieu_a, (4, 100.0)), (mathieu_a, (24, 1.0)), (mathieu_b, (24, 1.0))))
def test_characteristic_value_is_nan_outside_the_validated_region(call, args) -> None:
    m, q = args
    for device in krn.devices():
        if Feature.FLOAT64 not in device.target.features:
            continue
        assert np.isnan(call(m, np.array([q]), dtype=np.float64, device=device).numpy()).all(), (call.__name__, args)


@pytest.mark.parametrize(
    ("call", "m", "q"),
    (
        (mathieu_cem, 4, 50.0),
        (mathieu_cem, 11, 1.0),
        (mathieu_cem, 4, 0.05),
        (mathieu_sem, 4, 30.0),
    ),
)
def test_periodic_is_nan_outside_the_validated_region(call, m: int, q: float) -> None:
    for device in krn.devices():
        if Feature.FLOAT64 not in device.target.features:
            continue
        y, p = call(m, q, XS_DEG, dtype=np.float64, device=device)
        assert np.isnan(y.numpy()).all() and np.isnan(p.numpy()).all(), (call.__name__, m, q)


def test_negative_orders_are_refused() -> None:
    with pytest.raises(ValueError, match="order m >= 0"):
        mathieu_a(-1, QS)
    with pytest.raises(ValueError, match="order m >= 1"):
        mathieu_b(0, QS)
    with pytest.raises(ValueError, match="order m >= 0"):
        mathieu_cem(-1, 1.0, XS_DEG)
    with pytest.raises(ValueError, match="order m >= 1"):
        mathieu_sem(0, 1.0, XS_DEG)
