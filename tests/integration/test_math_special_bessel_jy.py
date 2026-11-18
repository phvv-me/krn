"""The Bessel functions of real order J(v, x) and Y(v, x) (jv and yv) of `krn.math` on every device `krn.devices()`
lists, against scipy.special in float64 over orders from -255.5 to 255.5 and x from 1e-3 to 3000, plus the special
values. The bounds are fractions of the local amplitude sqrt(J**2 + Y**2): 1e-12 in float64 (the worst measured against
mpmath on neon is 3.1e-14) and 4e-5 in float32 (the worst measured on apple_m4 is 1.7e-5). scipy 1.18 gives J = +inf and
Y = -inf at order -255.5 wherever its J overflows (x up to 10.17), where mpmath gives J = -inf and Y = 0; the test
asserts the mpmath values at those points. The one float32 point the reflection cannot reach, J(-40.1, 3), needs
Y(40.1, 3) beyond the float32 range and is left out of the float32 check. Above x = 300 the Hankel expansion with
forward recurrences takes over (measured on apple_m4 and neon against mpmath at x from 301 to 3000: the same bounds
hold). The grid holds the zeros of J(0), J(1), J(5) and J(6), and of J(0) near 300, with the integer orders 1, 5, 6 and
-6: at those points an order's ratio of Bessel values is infinite, and jv and yv must still return the finite values.
Outside |v| at most 255.5 the functions are NaN, as documented in `krn.math.jv`; at x = +infinity the limit 0 is
returned where scipy gives NaN."""

import numpy as np
import pytest
import scipy.special as sp

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError

F64_RELATIVE = 1e-12
F32_RELATIVE = 4e-5
F32_MAX = float(np.finfo(np.float32).max)
F32_TINY = float(np.finfo(np.float32).tiny)
ORDERS = np.array(
    [
        0.0,
        0.3,
        0.5,
        1.0 / 3.0,
        2.0 / 3.0,
        1.0,
        1.7,
        3.2,
        5.0,
        6.0,
        10.6,
        40.1,
        120.5,
        255.5,
        -0.3,
        -0.5,
        -1.0 / 3.0,
        -2.0 / 3.0,
        -1.7,
        -6.0,
        -7.3,
        -40.1,
        -255.5,
    ]
)
# the zeros of J(0), J(1), J(5) and J(6) (and of J(0) near 300): at a zero of J(k) the ratio J(k + 1) / J(k) is
# infinite, which is where a product of ratios used to go to NaN for the order k + 1
ZEROS = np.concatenate([sp.jn_zeros(k, 8) for k in (0, 1, 5, 6)] + [sp.jn_zeros(0, 100)[94:97]])
XS = np.unique(
    np.concatenate(
        [
            np.geomspace(1e-3, 300.0, 25),
            [0.5, 1.9, 2.0, 2.0000001, 5.0, 9.5, 10.0],
            [301.0, 350.0, 500.0, 1000.0, 3000.0],
            ZEROS,
        ]
    )
)
V = np.repeat(ORDERS, XS.size)
X = np.tile(XS, ORDERS.size)
SCIPY_J = sp.jv(V, X)
# at order -255.5, Y(-a) = -J(a) exactly, since cos(a pi) = 0 at a half-integer; scipy's cos(255.5 pi) is 6e-17 off
# zero, and times Y(255.5) near x = 11.8 that is 8e292 where mpmath gives 0, so the reference is -J(255.5) there
SCIPY_Y = np.where(V == -255.5, -sp.jv(255.5, X), sp.yv(V, X))
# scipy's Y(255.5, x) overflows to -inf at the zero of J(0) near 11.79, where the value is -1.0251823342768196e306
# (mpmath)
SCIPY_Y[(V == 255.5) & (X == 11.791534439014281)] = -1.0251823342768196e306
AMPLITUDE = np.hypot(SCIPY_J, SCIPY_Y)
MPMATH_SIGN_CASE = (V == -255.5) & ~np.isfinite(SCIPY_J)
FLOAT32_EXCLUDED = MPMATH_SIGN_CASE | ((V == -40.1) & (X == 3.0))


@kernel
def jy_each[F: T.fp](v: Vector[F], x: Vector[F], j_out: Vector[F], y_out: Vector[F]) -> None:
    for i in items(v.shape[0]):
        j_out[i] = math.jv(v[i], x[i])
        y_out[i] = math.yv(v[i], x[i])


def _run(device, v: np.ndarray, x: np.ndarray, dtype) -> tuple[np.ndarray, np.ndarray]:
    j = np.zeros(v.size, dtype)
    y = np.zeros(v.size, dtype)
    jy_each[device](v.astype(dtype), x.astype(dtype), j, y, launch=Items(v.size))
    return j, y


def _rounded_to_float32(w: np.ndarray) -> np.ndarray:
    """The float64 reference rounded to float32, with an explicit infinity where the value is past the float32 range."""
    return np.where(np.abs(w) > F32_MAX, np.copysign(np.inf, w), w).astype(np.float32).astype(np.float64)


def _assert_within(got: np.ndarray, want: np.ndarray, relative: float, label: str, keep: np.ndarray) -> None:
    """Equal, or both NaN, or within relative * amplitude (plus the float32 tiny floor) of a finite want; an infinite
    want must be matched exactly."""
    got64 = got.astype(np.float64)[keep]
    want = want[keep]
    amplitude = AMPLITUDE[keep]
    exact = (got64 == want) | (np.isnan(got64) & np.isnan(want))
    with np.errstate(invalid="ignore", over="ignore"):
        close = np.isfinite(want) & np.isfinite(got64) & (np.abs(got64 - want) <= relative * amplitude + F32_TINY)
    bad = ~(exact | close)
    assert not bad.any(), (label, list(zip(V[keep][bad], X[keep][bad], got64[bad], want[bad], strict=True))[:8])


def _assert_mpmath_sign_case(j: np.ndarray, y: np.ndarray, label: str) -> None:
    """scipy's J and Y at order -255.5 are the wrong sign where its J overflows; mpmath gives J = -inf and Y = 0 there
    (the underflow of a value that is -0.0 in mpmath, whose sign of zero is not asserted)."""
    assert np.all(np.isneginf(j[MPMATH_SIGN_CASE].astype(np.float64))), label
    assert np.all(y[MPMATH_SIGN_CASE].astype(np.float64) == 0.0), label


def test_bessel_real_order_on_every_device() -> None:
    everything = np.ones(V.size, dtype=bool)
    for device in krn.devices():
        arch = device.target.arch
        if device.target.no_float64:
            j, y = _run(device, V, X, np.float32)
            keep = everything & ~FLOAT32_EXCLUDED
            _assert_within(j, _rounded_to_float32(SCIPY_J), F32_RELATIVE, f"J float32 on {arch}", keep)
            _assert_within(y, _rounded_to_float32(SCIPY_Y), F32_RELATIVE, f"Y float32 on {arch}", keep)
            _assert_mpmath_sign_case(j, y, f"order -255.5 float32 on {arch}")
            with pytest.raises(TargetError, match="64-bit"):
                _run(device, V, X, np.float64)
            continue
        j, y = _run(device, V, X, np.float64)
        keep = everything & ~MPMATH_SIGN_CASE
        _assert_within(j, SCIPY_J, F64_RELATIVE, f"J float64 on {arch}", keep)
        _assert_within(y, SCIPY_Y, F64_RELATIVE, f"Y float64 on {arch}", keep)
        _assert_mpmath_sign_case(j, y, f"order -255.5 float64 on {arch}")


def test_bessel_real_order_special_values_on_every_device() -> None:
    v = np.array([0.0, 0.5, -0.5, -1.0, 0.0, 1.0, 0.5, 3.0, 0.5, np.nan, 300.0, 1.0, 3.0, 0.5, -2.0])
    x = np.array([0.0, 0.0, 0.0, 0.0, np.inf, np.inf, 1.0, -2.0, -1.0, 1.0, 1.0, 301.0, np.nan, -2.0, -1.0])
    for device in krn.devices():
        dtype = np.float32 if device.target.no_float64 else np.float64
        j, y = (a.astype(np.float64) for a in _run(device, v, x, dtype))
        assert j[0] == 1.0 and y[0] == -np.inf, "J(0, 0) = 1 and Y(0, 0) = -inf"
        assert j[1] == 0.0 and y[1] == -np.inf, "positive order at x = 0"
        # Y(-1/2, x) is J(1/2, x), so it is zero at x = 0: the limit, where SciPy gives -inf (owner, 2026-11-18)
        assert j[2] == np.inf and y[2] == 0.0 and not np.signbit(y[2]), "the order -1/2 at x = 0"
        assert j[3] == 0.0 and np.signbit(j[3]) and y[3] == np.inf, "negative integer order at x = 0"
        assert j[4] == 0.0 and y[4] == 0.0, "the limit at x = +infinity"
        assert j[5] == 0.0 and y[5] == 0.0, "the limit at x = +infinity"
        assert abs(j[6] - sp.jv(0.5, 1.0)) < 1e-6, "J(1/2, 1)"
        assert abs(j[7] - sp.jv(3.0, -2.0)) < 1e-6 and np.isnan(y[7]), "J(3, -2) = -J(3, 2) and Y at negative x"
        assert np.isnan(j[8]) and np.isnan(y[8]), "non-integer order at negative x"
        assert np.isnan(j[9]) and np.isnan(y[9]), "NaN order"
        assert j[10] == 0.0 and y[10] == -np.inf, "an order above 255.5 at a small argument: J underflows, Y overflows"
        amplitude_301 = float(np.hypot(sp.jv(1.0, 301.0), sp.yv(1.0, 301.0)))
        relative_301 = F32_RELATIVE if dtype == np.float32 else F64_RELATIVE
        assert abs(j[11] - sp.jv(1.0, 301.0)) <= relative_301 * amplitude_301, "J(1, 301): the Hankel route"
        assert abs(y[11] - sp.yv(1.0, 301.0)) <= relative_301 * amplitude_301, "Y(1, 301): the Hankel route"
        assert np.isnan(j[12]) and np.isnan(y[12]), "NaN argument"
        assert np.isnan(j[13]) and np.isnan(y[13]), "non-integer order at negative x"
        assert abs(j[14] - sp.jv(-2.0, -1.0)) < 1e-6 and np.isnan(y[14]), "J(-2, -1) = J(-2, 1) at a negative integer"
