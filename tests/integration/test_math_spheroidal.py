"""The prolate and oblate spheroidal characteristic values and angular functions against scipy.special on every device
`krn.devices()` lists, the closed form at c = 0 (the associated Legendre function P_n^m, from scipy's lpmv with the
Condon-Shortley phase removed), the _cv variants, and NaN outside the validated region (module docstring). A target
without FLOAT64 refuses float64 by name, with its remedy."""

import numpy as np
import pytest
import scipy.special as sp

import krn
from krn.errors import TargetError
from krn.facts.targets import Feature
from krn.math import obl_ang1, obl_ang1_cv, obl_cv, pro_ang1, pro_ang1_cv, pro_cv

ANGLE_X = np.array([-0.9, -0.6, -0.3, 0.0, 0.2, 0.5, 0.85])
CV_C = np.array([0.0, 0.2, 1.0, 3.0, 7.0, 15.0, 30.0])


@pytest.mark.parametrize(("m", "n"), ((0, 0), (0, 1), (1, 2), (2, 2), (5, 7), (10, 10), (0, 30), (10, 30)))
def test_characteristic_values_match_scipy_on_every_device(m: int, n: int) -> None:
    for device in krn.devices():
        for function, reference in ((pro_cv, sp.pro_cv), (obl_cv, sp.obl_cv)):
            if Feature.FLOAT64 in device.target.features:
                got = function(m, n, CV_C, dtype=np.float64, device=device).numpy()
                want = reference(m, n, CV_C)
                assert np.all(np.abs(got - want) <= 1e-12 * np.maximum(np.abs(want), 1.0)), (function.__name__, m, n)
            else:
                with pytest.raises(TargetError, match="is not available on") as refused:
                    function(m, n, CV_C, dtype=np.float64, device=device)
                assert "Instead:" in str(refused.value), str(refused.value)


@pytest.mark.parametrize(("m", "n"), ((0, 0), (0, 3), (3, 4), (8, 8), (8, 12)))
def test_angular_functions_match_scipy_on_every_device(m: int, n: int) -> None:
    for c in (0.0, 0.5, 2.0, 10.0):
        for device in krn.devices():
            for function, reference in ((pro_ang1, sp.pro_ang1), (obl_ang1, sp.obl_ang1)):
                if Feature.FLOAT64 in device.target.features:
                    value, slope = function(m, n, c, ANGLE_X, dtype=np.float64, device=device)
                    want, want_slope = reference(m, n, c, ANGLE_X)
                    scale = max(np.max(np.abs(want)), 1.0)
                    slope_scale = max(np.max(np.abs(want_slope)), 1.0)
                    assert np.all(np.abs(value.numpy() - want) <= 1e-10 * scale), (function.__name__, m, n, c)
                    assert np.all(np.abs(slope.numpy() - want_slope) <= 1e-10 * slope_scale), (
                        function.__name__,
                        m,
                        n,
                        c,
                    )
                else:
                    with pytest.raises(TargetError, match="is not available on") as refused:
                        function(m, n, c, ANGLE_X, dtype=np.float64, device=device)
                    assert "Instead:" in str(refused.value), str(refused.value)


@pytest.mark.parametrize(("m", "n"), ((0, 0), (2, 3), (5, 7), (8, 10)))
def test_characteristic_values_match_scipy_in_float32_on_every_device(m: int, n: int) -> None:
    c = np.array([0.0, 0.2, 1.0, 3.0, 7.0, 15.0])
    for device in krn.devices():
        for function, reference in ((pro_cv, sp.pro_cv), (obl_cv, sp.obl_cv)):
            got = function(m, n, c, dtype=np.float32, device=device).numpy().astype(np.float64)
            want = reference(m, n, c)
            assert np.all(np.abs(got - want) <= 1e-6 * np.maximum(np.abs(want), 1.0)), (function.__name__, m, n)


@pytest.mark.parametrize(("m", "n"), ((0, 0), (0, 3), (3, 4), (4, 8)))
def test_angular_functions_match_scipy_in_float32_on_every_device(m: int, n: int) -> None:
    for c in (0.0, 0.5, 2.0, 10.0):
        for device in krn.devices():
            for function, reference in ((pro_ang1, sp.pro_ang1), (obl_ang1, sp.obl_ang1)):
                value, slope = function(m, n, c, ANGLE_X, dtype=np.float32, device=device)
                want, want_slope = reference(m, n, c, ANGLE_X)
                assert np.all(np.abs(value.numpy().astype(np.float64) - want) <= 3e-3 * max(np.max(np.abs(want)), 1.0))
                slope_scale = max(np.max(np.abs(want_slope)), 1.0)
                assert np.all(np.abs(slope.numpy().astype(np.float64) - want_slope) <= 3e-3 * slope_scale), (m, n, c)


@pytest.mark.parametrize(
    ("call", "args"),
    (
        (pro_cv, (2, 11, np.array([1.0]))),
        (pro_cv, (0, 0, np.array([20.0]))),
        (pro_ang1, (5, 5, 1.0, np.array([0.5]))),
        (pro_ang1, (0, 9, 1.0, np.array([0.5]))),
    ),
)
def test_outside_the_float32_region_is_nan(call, args) -> None:
    for device in krn.devices():
        out = call(*args, dtype=np.float32, device=device)
        outputs = out if isinstance(out, tuple) else (out,)
        for result in outputs:
            assert np.isnan(result.numpy()).all(), (call.__name__, args[:2], device.alias)


@pytest.mark.parametrize(("m", "n"), ((2, 16), (4, 20)))
def test_high_degree_angular_functions_match_scipy_to_1e8(m: int, n: int) -> None:
    for device in krn.devices():
        if Feature.FLOAT64 not in device.target.features:
            continue
        value, slope = pro_ang1(m, n, 2.0, ANGLE_X, dtype=np.float64, device=device)
        want, want_slope = sp.pro_ang1(m, n, 2.0, ANGLE_X)
        assert np.all(np.abs(value.numpy() - want) <= 1e-8 * np.max(np.abs(want))), (m, n)
        assert np.all(np.abs(slope.numpy() - want_slope) <= 1e-8 * max(np.max(np.abs(want_slope)), 1.0)), (m, n)


@pytest.mark.parametrize(("m", "n"), ((0, 0), (0, 4), (1, 3), (2, 2), (3, 6), (4, 9)))
def test_zero_c_is_the_associated_legendre_function(m: int, n: int) -> None:
    """At c = 0 the angular function is P_n^m, the normalisation S(0) = P_n^m(0), without the Condon-Shortley phase:
    scipy's lpmv carries (-1)^m, so the reference is (-1)^m lpmv(m, n, x)."""
    sign = -1.0 if m % 2 else 1.0
    for device in krn.devices():
        if Feature.FLOAT64 not in device.target.features:
            continue
        value, _ = pro_ang1(m, n, 0.0, ANGLE_X, dtype=np.float64, device=device)
        want = sign * sp.lpmv(m, n, ANGLE_X)
        assert np.all(np.abs(value.numpy() - want) <= 1e-12 * np.max(np.abs(want))), (m, n)


@pytest.mark.parametrize(("m", "n"), ((0, 2), (3, 5)))
def test_given_characteristic_value_gives_the_same_function(m: int, n: int) -> None:
    for device in krn.devices():
        if Feature.FLOAT64 not in device.target.features:
            continue
        cv = pro_cv(m, n, np.full(ANGLE_X.shape, 2.0), dtype=np.float64, device=device).numpy()
        direct, direct_slope = pro_ang1(m, n, 2.0, ANGLE_X, dtype=np.float64, device=device)
        given, given_slope = pro_ang1_cv(
            m, n, np.full(ANGLE_X.shape, 2.0), cv, ANGLE_X, dtype=np.float64, device=device
        )
        assert np.allclose(given.numpy(), direct.numpy(), rtol=1e-13, atol=0.0), (m, n)
        assert np.allclose(given_slope.numpy(), direct_slope.numpy(), rtol=1e-13, atol=0.0), (m, n)
        cv_oblate = obl_cv(m, n, np.full(ANGLE_X.shape, 2.0), dtype=np.float64, device=device).numpy()
        direct_o, _ = obl_ang1(m, n, 2.0, ANGLE_X, dtype=np.float64, device=device)
        given_o, _ = obl_ang1_cv(m, n, np.full(ANGLE_X.shape, 2.0), cv_oblate, ANGLE_X, dtype=np.float64, device=device)
        assert np.allclose(given_o.numpy(), direct_o.numpy(), rtol=1e-13, atol=0.0), (m, n)


@pytest.mark.parametrize(
    ("call", "args"),
    (
        (pro_cv, (11, 11, np.array([1.0]))),
        (pro_cv, (2, 31, np.array([1.0]))),
        (pro_cv, (0, 0, np.array([31.0]))),
        (pro_ang1, (9, 9, 1.0, np.array([0.5]))),
        (pro_ang1, (2, 2, 1.0, np.array([0.95]))),
        (pro_ang1, (2, 2, 11.0, np.array([0.5]))),
        (obl_ang1, (2, 21, 1.0, np.array([0.5]))),
    ),
)
def test_outside_the_validated_region_is_nan(call, args) -> None:
    for device in krn.devices():
        if Feature.FLOAT64 not in device.target.features:
            continue
        out = call(*args, dtype=np.float64, device=device)
        outputs = out if isinstance(out, tuple) else (out,)
        for result in outputs:
            assert np.isnan(result.numpy()).all(), (call.__name__, args[:2], device.alias)
