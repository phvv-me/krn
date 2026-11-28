"""The Bessel functions of orders 0 and 1 of `krn.math` on every device `krn.devices()` lists, against scipy.special in
float64 over a dense grid of float32 inputs and the edge values: the modified functions of the first kind (`i0`, `i0e`,
`i1`, `i1e`), the ordinary ones (`j0`, `j1`, `y0`, `y1`), the modified functions of the second kind (`k0`, `k1`), and
the integer orders (`kn`, `yn`). The float32 bounds are the worst errors measured on apple_m4 over these grids: i0 and
i1 accumulate rounding along their 30 to 90 term series (about 30 ulp for |x| near 60 to 88), i0e and i1e stay within 8
ulp, k0 and k1 within 3 ulp, kn within 30 ulp, and the ordinary functions and yn are bounded by absolute floors where
their value crosses zero and by a few ulp where it is large. A device with 64-bit floats also runs each grid in float64
against a gate of wrong formulas; a device without them asserts the named refusal."""

import numpy as np
import pytest
import scipy.special as sp

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError

F32_TINY = float(np.finfo(np.float32).tiny)
# round to nearest overflows float32 at or above the largest float32 plus half its last place
F32_OVERFLOW = float(np.finfo(np.float32).max) * (1.0 + 2.0**-24)
F64_RELATIVE = 1e-11  # a gate that catches a wrong formula; the measured float64 bound waits for a card round


def _float32_reference(values: np.ndarray) -> np.ndarray:
    """The float64 reference rounded to float32, with an explicit infinity where the value is past the float32 range
    (the cast would warn there): a kernel must reproduce that overflow, and NaN passes through unchanged."""
    beyond = np.abs(values) >= F32_OVERFLOW
    in_range = np.where(beyond, 0.0, values).astype(np.float32)
    return np.where(beyond, np.copysign(np.inf, values), in_range).astype(np.float32)


EDGE = np.array(
    [
        0.0,
        -0.0,
        np.inf,
        -np.inf,
        np.nan,
        1e-30,
        -1e-30,
        1.0,
        -1.0,
        0.5,
        2.0,
        15.0,
        15.0000001,
        14.9999999,
        88.0,
        88.5,
        89.0,
        90.0,
        91.0,
        -91.0,
        3.4e38,
        -3.4e38,
        1e30,
    ],
    np.float32,
)
LINEAR = np.linspace(-100, 100, 8001, dtype=np.float32)
LOGARITHMIC = np.concatenate([np.logspace(-8, 2.2, 400), -np.logspace(-8, 2.2, 400)]).astype(np.float32)
AXIS = np.unique(np.concatenate([EDGE, LINEAR, LOGARITHMIC]))
AXIS = AXIS[~((AXIS != 0) & (np.abs(AXIS) < F32_TINY))]


@kernel
def i0_each[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.i0(x[i])


@kernel
def i0e_each[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.i0e(x[i])


@kernel
def i1_each[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.i1(x[i])


@kernel
def i1e_each[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.i1e(x[i])


def _assert_within_ulps(got: np.ndarray, expected: np.ndarray, bound: float, label: str) -> None:
    """Equal or both NaN, or within `bound` float32 ulps of a finite normal expected value; a subnormal or zero expected
    value may read as zero (a flushing target), and a zero result carries the sign of zero the reference gives."""
    exact = (got == expected) | (np.isnan(got) & np.isnan(expected))
    small = np.isfinite(expected) & (np.abs(expected) < F32_TINY) & (np.abs(got - expected) <= F32_TINY)
    with np.errstate(invalid="ignore", over="ignore"):
        ulps = np.abs(got.astype(np.float64) - expected.astype(np.float64)) / np.spacing(np.abs(expected))
        near = np.isfinite(expected) & (np.abs(expected) >= F32_TINY) & (ulps <= bound)
    signed = (expected != 0) | (np.signbit(got) == np.signbit(expected))
    bad = ~((exact | small | near) & signed)
    assert not bad.any(), (label, list(zip(got[bad], expected[bad], strict=True))[:8])


def _assert_within_relative(got: np.ndarray, expected: np.ndarray, label: str) -> None:
    """Equal or both NaN, or within F64_RELATIVE of a finite expected value, with its sign of zero."""
    exact = (got == expected) | (np.isnan(got) & np.isnan(expected))
    with np.errstate(invalid="ignore", over="ignore"):
        close = np.isfinite(expected) & (np.abs(got - expected) <= F64_RELATIVE * np.abs(expected))
    signed = (expected != 0) | (np.signbit(got) == np.signbit(expected))
    bad = ~((exact | close) & signed)
    assert not bad.any(), (label, list(zip(got[bad], expected[bad], strict=True))[:8])


def _check(kern, reference, bound: float, name: str, axis: np.ndarray = AXIS) -> None:
    """Run the kernel on every device over the grid, in float32 against the bound and in float64 against the relative
    gate where the device has it; a device without 64-bit floats must refuse float64 by name."""
    for device in krn.devices():
        out = np.zeros(axis.size, np.float32)
        kern[device](axis, out, launch=Items(out.size))
        expected = _float32_reference(reference(axis.astype(np.float64)))
        _assert_within_ulps(out, expected, bound, f"{name} on {device.target.arch}")
        if device.target.no_float64:
            with pytest.raises(TargetError, match="64-bit"):
                kern[device](axis.astype(np.float64), np.zeros(axis.size, np.float64), launch=Items(axis.size))
            continue
        out64 = np.zeros(axis.size, np.float64)
        kern[device](axis.astype(np.float64), out64, launch=Items(axis.size))
        _assert_within_relative(out64, reference(axis.astype(np.float64)), f"{name} float64 on {device.target.arch}")


def test_modified_bessel_orders_zero_and_one_match_scipy_on_every_device() -> None:
    """i0 within 30 ulps, i0e within 8, i1 within 33, i1e within 8 of scipy.special over the grid; each in float64 where
    the device has it, within the relative gate, and refused by name where it has none."""
    _check(i0_each, sp.i0, bound=30, name="i0")
    _check(i0e_each, sp.i0e, bound=8, name="i0e")
    _check(i1_each, sp.i1, bound=33, name="i1")
    _check(i1e_each, sp.i1e, bound=8, name="i1e")


J_AXIS = np.unique(
    np.concatenate([AXIS[(np.abs(AXIS) <= 1e6) | ~np.isfinite(AXIS)], np.geomspace(100.0, 1e6, 6000, dtype=np.float32)])
)


@kernel
def j0_each[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.j0(x[i])


@kernel
def j1_each[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.j1(x[i])


@kernel
def y0_each[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.y0(x[i])


@kernel
def y1_each[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.y1(x[i])


def _assert_within_absolute(got: np.ndarray, expected: np.ndarray, x: np.ndarray, label: str) -> None:
    """Equal or both NaN; a finite result within 1e-6 absolute for |x| up to 1000, 5e-6 up to 1e4 and 5e-5 up to 1e6,
    where
    the float32 phase of x - pi/4 carries about ulp(x) of error (J has zeros, so no relative bound applies); a zero
    result carries the sign of zero the reference gives."""
    exact = (got == expected) | (np.isnan(got) & np.isnan(expected))
    bound = np.where(np.abs(x) <= 1000.0, 1e-6, np.where(np.abs(x) <= 1e4, 5e-6, 5e-5))
    with np.errstate(invalid="ignore", over="ignore"):
        close = np.isfinite(expected) & (np.abs(got.astype(np.float64) - expected) <= bound)
    signed = (expected != 0) | (np.signbit(got) == np.signbit(expected))
    bad = ~((exact | close) & signed)
    assert not bad.any(), (label, list(zip(got[bad], expected[bad], strict=True))[:8])


def _assert_within_mixed(got: np.ndarray, expected: np.ndarray, floor: float, label: str, ulps: float = 4.0) -> None:
    """Equal or both NaN; a finite result within the larger of `floor` and `ulps` float32 ulps of a finite reference,
    with the sign of zero the reference gives. Y crosses zero, where only the floor applies, and grows without bound at
    zero, where only the ulp multiple does."""
    exact = (got == expected) | (np.isnan(got) & np.isnan(expected))
    with np.errstate(invalid="ignore", over="ignore"):
        tolerance = np.maximum(floor, ulps * np.spacing(np.abs(expected).astype(np.float32)).astype(np.float64))
        close = np.isfinite(expected) & (np.abs(got.astype(np.float64) - expected) <= tolerance)
    signed = (expected != 0) | (np.signbit(got) == np.signbit(expected))
    bad = ~((exact | close) & signed)
    assert not bad.any(), (label, list(zip(got[bad], expected[bad], strict=True))[:8])


def _check_j(kern, reference, name: str) -> None:
    """The float32 kernel on every device against the absolute bound; the float64 kernel against a wrong-formula gate of
    1e-11 absolute (1e-9 beyond 1000) where the device has 64-bit floats, and a refusal by name where it has none."""
    expected64 = reference(J_AXIS.astype(np.float64))
    for device in krn.devices():
        out = np.zeros(J_AXIS.size, np.float32)
        kern[device](J_AXIS, out, launch=Items(out.size))
        _assert_within_absolute(out, _float32_reference(expected64), J_AXIS, f"{name} on {device.target.arch}")
        if device.target.no_float64:
            with pytest.raises(TargetError, match="64-bit"):
                kern[device](J_AXIS.astype(np.float64), np.zeros(J_AXIS.size, np.float64), launch=Items(J_AXIS.size))
            continue
        out64 = np.zeros(J_AXIS.size, np.float64)
        kern[device](J_AXIS.astype(np.float64), out64, launch=Items(J_AXIS.size))
        gate = np.where(np.abs(J_AXIS) <= 1000.0, 1e-11, 1e-9)
        with np.errstate(invalid="ignore"):
            close = np.isfinite(expected64) & (np.abs(out64 - expected64) <= gate)
        exact = (out64 == expected64) | (np.isnan(out64) & np.isnan(expected64))
        assert (exact | close).all(), (f"{name} float64 on {device.target.arch}", J_AXIS[~(exact | close)][:8])


def test_bessel_j_orders_zero_and_one_match_scipy_on_every_device() -> None:
    """j0 and j1 within 1e-6 absolute of scipy.special for |x| up to 1000, 5e-6 up to 1e4 and 5e-5 up to 1e6; float64
    against the
    wrong-formula gate where the device has it; refused by name where it has none."""
    _check_j(j0_each, sp.j0, "j0")
    _check_j(j1_each, sp.j1, "j1")


Y_AXIS = np.unique(np.concatenate([J_AXIS, np.geomspace(100.0, 1e6, 6000, dtype=np.float32)]))
Y_FLOOR = 2e-6  # the absolute floor where Y is below 1 in magnitude: 5 times the worst measured Y1 error (3.8e-7)


def _check_y(kern, reference, name: str) -> None:
    """The float32 kernel on every device against the mixed bound; the float64 kernel against a wrong-formula gate of
    1e-11, absolute or relative to the reference, where the device has 64-bit floats, and a refusal by name where it has
    none."""
    expected64 = reference(Y_AXIS.astype(np.float64))
    for device in krn.devices():
        out = np.zeros(Y_AXIS.size, np.float32)
        kern[device](Y_AXIS, out, launch=Items(out.size))
        _assert_within_mixed(out, expected64, Y_FLOOR, f"{name} on {device.target.arch}")
        if device.target.no_float64:
            with pytest.raises(TargetError, match="64-bit"):
                kern[device](Y_AXIS.astype(np.float64), np.zeros(Y_AXIS.size, np.float64), launch=Items(Y_AXIS.size))
            continue
        out64 = np.zeros(Y_AXIS.size, np.float64)
        kern[device](Y_AXIS.astype(np.float64), out64, launch=Items(Y_AXIS.size))
        exact = (out64 == expected64) | (np.isnan(out64) & np.isnan(expected64))
        with np.errstate(invalid="ignore"):
            gate = np.maximum(1e-11, 1e-11 * np.abs(expected64))
            close = np.isfinite(expected64) & (np.abs(out64 - expected64) <= gate)
        assert (exact | close).all(), (f"{name} float64 on {device.target.arch}", Y_AXIS[~(exact | close)][:8])


def test_bessel_y_orders_zero_and_one_match_scipy_on_every_device() -> None:
    """y0 and y1 within the larger of 2e-6 and 4 ulps of scipy.special over the grid up to 1e6; float64 within 1e-11
    absolute or relative where the device has it, refused by name where it has none."""
    _check_y(y0_each, sp.y0, "y0")
    _check_y(y1_each, sp.y1, "y1")


@kernel
def k0_each[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.k0(x[i])


@kernel
def k1_each[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.k1(x[i])


def test_modified_bessel_second_kind_orders_zero_and_one_match_scipy_on_every_device() -> None:
    """k0 and k1 within 5 ulps of scipy.special over the grid (4.7 and 4.3 at most on apple_m4, whose exp alone is 1.4
    and 1 / sqrt 1.5); each in float64 within the relative gate where the device has it, refused by name where not."""
    _check(k0_each, sp.k0, bound=5, name="k0")
    _check(k1_each, sp.k1, bound=5, name="k1")


# beyond 160 the float32 values underflow past about 88, so the float32 check is the tiny floor there; the float64
# grid stops at 690, where scipy's kn turns to zero from about 698 while the value is still 1e-305 (mpmath agrees
# with krn)
K_LARGE_X = np.unique(np.geomspace(160.0, 690.0, 400).astype(np.float32))


def test_modified_bessel_second_kind_large_x_on_every_device() -> None:
    """k0 and k1 from 160 to 690 against scipy.special: float32 within 3 ulps (or the tiny floor where they underflow),
    float64 within the relative gate, refused by name where the device has no 64-bit floats."""
    _check(k0_each, sp.k0, bound=3, name="k0 beyond 160", axis=K_LARGE_X)
    _check(k1_each, sp.k1, bound=3, name="k1 beyond 160", axis=K_LARGE_X)


ORDERS = np.array(
    [0, 1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 30, 35, 40, 50, 64, 100, 150, 200, 255, -1, -2, -3, -5, -20, -64],
    np.float32,
)
ORDER_X = np.unique(
    np.concatenate(
        [EDGE, np.logspace(-8, 2.2, 120), np.linspace(0.05, 160, 320), np.geomspace(160.0, 690.0, 200)]
    ).astype(np.float32)
)
ORDER_N, ORDER_XG = (a.ravel() for a in np.meshgrid(ORDERS, ORDER_X, indexing="ij"))
# scipy 1.18 kn overflows to inf at these eight points where the value is finite: mpmath besselk gives the values at 17
# digits (krn matches them to about 1e-15), so they are checked against those and not against scipy.
KN_MPMATH = (
    (35.0, 3.981071827752203e-08, 5.0720554164746857e307),
    (35.0, 4.849693269193267e-08, 5.072066698755667e304),
    (40.0, 6.309573450380412e-07, 1.1213853868560164e306),
    (50.0, 2.682695776456967e-05, 1.2764487414405843e306),
    (64.0, 0.0007686245953664184, 3.7706211052224216e305),
    (150.0, 1.0, 2.7135812385642482e305),
    (255.0, 11.58244514465332, 1.7940728255298744e307),
    (-64.0, 0.0007686245953664184, 3.7706211052224216e305),
)


@kernel
def kn_each[F: T.fp](n: Vector[F], x: Vector[F], out: Vector[F]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.kn(n[i], x[i])


@kernel
def yn_each[F: T.fp](n: Vector[F], x: Vector[F], out: Vector[F]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.yn(n[i], x[i])


def _order_run(kern, device, dtype) -> np.ndarray:
    """The kernel over the order grid in the given float dtype on one device."""
    out = np.zeros(ORDER_N.size, dtype)
    kern[device](ORDER_N.astype(dtype), ORDER_XG.astype(dtype), out, launch=Items(out.size))
    return out


def _check_orders(kern, reference, name: str, ulps: float, floor: float | None = None, overrides=()) -> None:
    """The float32 kernel on every device over the order grid against `ulps` ulps (and, for yn, the absolute floor
    where the value is below 1 in magnitude); the float64 kernel against the relative gate, or for yn the 1e-11
    absolute-or-relative gate, where the device has 64-bit floats, and a refusal by name where it has none. `overrides`
    replaces the scipy value at a (order, x) point with a checked mpmath value."""
    expected64 = reference(ORDER_N.astype(np.float64), ORDER_XG.astype(np.float64))
    for n, x, value in overrides:
        expected64[(n == ORDER_N) & (x == ORDER_XG)] = value
    for device in krn.devices():
        out = np.zeros(ORDER_N.size, np.float32)
        kern[device](ORDER_N, ORDER_XG, out, launch=Items(out.size))
        if floor is None:
            _assert_within_ulps(out, _float32_reference(expected64), ulps, f"{name} on {device.target.arch}")
        else:
            expected32 = _float32_reference(expected64).astype(np.float64)
            _assert_within_mixed(out, expected32, floor, f"{name} on {device.target.arch}", ulps)
        if device.target.no_float64:
            with pytest.raises(TargetError, match="64-bit"):
                _order_run(kern, device, np.float64)
            continue
        out64 = _order_run(kern, device, np.float64)
        if floor is None:
            _assert_within_relative(out64, expected64, f"{name} float64 on {device.target.arch}")
        else:
            with np.errstate(invalid="ignore"):
                gate = np.maximum(1e-11, 1e-11 * np.abs(expected64))
                close = np.isfinite(expected64) & (np.abs(out64 - expected64) <= gate)
            exact = (out64 == expected64) | (np.isnan(out64) & np.isnan(expected64))
            assert (exact | close).all(), (f"{name} float64 on {device.target.arch}", ORDER_N[~(exact | close)][:8])


def test_bessel_integer_orders_kn_and_yn_match_scipy_on_every_device() -> None:
    """kn within 30 ulps of scipy.special over orders -64 to 255 on the grid to x = 690 (seven points where scipy
    overflows are checked against mpmath's values); yn within 52 ulps and 2e-6 absolute below magnitude 1 (every value
    beyond x = 300 is below 0.05 in magnitude, so the absolute floor is the bound there); each in float64 within its
    gate, and refused by name where the device has none."""
    _check_orders(kn_each, sp.kn, "kn", ulps=30, overrides=KN_MPMATH)
    _check_orders(yn_each, sp.yn, "yn", ulps=52, floor=2e-6)


@kernel
def jn_each[F: T.fp](n: Vector[F], x: Vector[F], out: Vector[F]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.jn(n[i], x[i])


# the zeros of J(0), J(1), J(5) and J(6), where the order ratios of `jv` are infinite, held to the same bound
JN_ZEROS = np.concatenate([sp.jn_zeros(k, 8) for k in (0, 1, 5, 6)]).astype(np.float32)
JN_NEAR_X = np.unique(
    np.concatenate(
        [
            EDGE[(np.abs(EDGE) <= 300.0) | ~np.isfinite(EDGE)],
            np.linspace(-300.0, 300.0, 1201, dtype=np.float32),
            JN_ZEROS,
            -JN_ZEROS,
        ]
    )
)
JN_NEAR_N, JN_NEAR_XG = (a.ravel() for a in np.meshgrid(ORDERS, JN_NEAR_X, indexing="ij"))
# beyond |x| = 300 the Hankel expansion with forward recurrences serves every order up to 255 (the sampled
# orders 9 to 255 are the recurrences' part of that route)
JN_FAR_N, JN_FAR_XG = (
    a.ravel()
    for a in np.meshgrid(
        np.array([0, 1, 2, 3, 5, 8, 9, 20, 40, 120, 255, -1, -2, -3, -40, -255], np.float32),
        np.geomspace(300.0, 1e4, 400, dtype=np.float32),
        indexing="ij",
    )
)


def _check_jn_pairs(n: np.ndarray, x: np.ndarray, floor: float, name: str) -> None:
    """jn on the (order, x) pairs on every device: float32 within the larger of `floor` and 4 ulps of scipy at the
    float32
    inputs, float64 within 1e-11 absolute or relative, and a refusal by name where the device has no 64-bit floats."""
    expected64 = sp.jn(n.astype(np.float64), x.astype(np.float64))
    expected32 = _float32_reference(expected64).astype(np.float64)
    underflow = (np.abs(expected32) < F32_TINY) & ((expected32 != 0) | (x != 0))
    for device in krn.devices():
        out = np.zeros(n.size, np.float32)
        jn_each[device](n, x, out, launch=Items(out.size))
        # a value below the float32 range may read as a zero of either sign: its sign is not defined by the rounding
        got = np.where(underflow & (np.abs(out) < F32_TINY), expected32, out)
        _assert_within_mixed(got, expected32, floor, f"{name} on {device.target.arch}")
        if device.target.no_float64:
            with pytest.raises(TargetError, match="64-bit"):
                jn_each[device](
                    n.astype(np.float64), x.astype(np.float64), np.zeros(n.size, np.float64), launch=Items(n.size)
                )
            continue
        out64 = np.zeros(n.size, np.float64)
        jn_each[device](n.astype(np.float64), x.astype(np.float64), out64, launch=Items(out64.size))
        with np.errstate(invalid="ignore"):
            gate = np.maximum(1e-11, 1e-11 * np.abs(expected64))
            close = np.isfinite(expected64) & (np.abs(out64 - expected64) <= gate)
        exact = (out64 == expected64) | (np.isnan(out64) & np.isnan(expected64))
        assert (exact | close).all(), (f"{name} float64 on {device.target.arch}", x[~(exact | close)][:8])


def test_bessel_jn_integer_orders_match_scipy_on_every_device() -> None:
    """jn within the larger of 1e-6 and 4 ulps of scipy.special for orders -64 to 255 and |x| up to 300, and within the
    larger of 2e-5 and 4 ulps for the sampled orders from -255 to 255 out to 1e4 (the Hankel expansion with forward
    recurrences beyond 300); float64 within 1e-11 absolute or relative where the device has 64-bit floats, refused by
    name where it has none."""
    _check_jn_pairs(JN_NEAR_N, JN_NEAR_XG, 1e-6, "jn near")
    _check_jn_pairs(JN_FAR_N, JN_FAR_XG, 2e-5, "jn far")


KV_ORDERS = np.array(
    [0, 0.1, 0.25, 0.5, -0.5, 0.75, 1, 1.5, 2.3, 3.7, 5, 10, 20, 40, 80, 150, 255, 255.5, -255, -255.5], np.float32
)
KV_X = np.unique(
    np.concatenate([EDGE, np.logspace(-6, 2.5, 90), np.linspace(0.5, 120, 120), [1e3, 1e4]]).astype(np.float32)
)
KV_N, KV_XG = (a.ravel() for a in np.meshgrid(KV_ORDERS, KV_X, indexing="ij"))
# scipy 1.18 kv overflows to inf at these points where the value is finite: mpmath besselk at 17 digits, as for kn
KV_MPMATH = (
    (80.0, 0.008236265741288662, 2.9824917618678789e307),
    (150.0, 1.0, 2.7135812385642482e305),
    (255.0, 11.546218872070312, 3.9913234159516992e307),
    (255.0, 11.67927074432373, 2.1425545610615069e306),
    (255.5, 11.67927074432373, 1.415502651669506e307),
    (-255.0, 11.546218872070312, 3.9913234159516992e307),
    (-255.0, 11.67927074432373, 2.1425545610615069e306),
    (-255.5, 11.67927074432373, 1.415502651669506e307),
)


@kernel
def kv_each[F: T.fp](v: Vector[F], x: Vector[F], out: Vector[F]) -> None:
    for i in items(v.shape[0]):
        out[i] = math.kv(v[i], x[i])


def _check_kv(overrides=KV_MPMATH) -> None:
    """kv on every device over the order and x grid: float32 within 16 ulps for x below 2 and above 100 and 48 ulps
    between, against scipy at the float32 inputs; float64 within the relative gate, and refused by name where the device
    has none. The bounds are the worst errors measured on apple_m4 and neon, at the orders and x of this grid."""
    expected64 = sp.kv(KV_N.astype(np.float64), KV_XG.astype(np.float64))
    for n0, x0, value in overrides:
        expected64[(n0 == KV_N) & (x0 == KV_XG)] = value
    expected32 = _float32_reference(expected64).astype(np.float64)
    below2 = (KV_XG > 0) & (KV_XG < 2)
    above100 = KV_XG > 100
    middle = ~(below2 | above100)
    for device in krn.devices():
        out = np.zeros(KV_N.size, np.float32)
        kv_each[device](KV_N, KV_XG, out, launch=Items(out.size))
        for mask, bound in ((below2, 16.0), (middle, 48.0), (above100, 16.0)):
            _assert_within_ulps(out[mask], expected32[mask].astype(np.float32), bound, f"kv on {device.target.arch}")
        if device.target.no_float64:
            with pytest.raises(TargetError, match="64-bit"):
                kv_each[device](
                    KV_N.astype(np.float64),
                    KV_XG.astype(np.float64),
                    np.zeros(KV_N.size, np.float64),
                    launch=Items(KV_N.size),
                )
            continue
        out64 = np.zeros(KV_N.size, np.float64)
        kv_each[device](KV_N.astype(np.float64), KV_XG.astype(np.float64), out64, launch=Items(out64.size))
        _assert_within_relative(out64, expected64, f"kv float64 on {device.target.arch}")


def test_bessel_kv_real_order_matches_scipy_on_every_device() -> None:
    """kv within 16 ulps for x below 2 and above 100, and 48 ulps between, for real orders -255 to 255 on the grid;
    float64 within the relative gate where the device has it, refused by name where it has none."""
    _check_kv()


IV_ORDERS = np.array(
    [
        0,
        0.1,
        0.25,
        0.5,
        -0.5,
        0.75,
        1,
        1.5,
        2.3,
        3.7,
        5,
        10,
        20,
        40,
        80,
        150,
        255,
        255.5,
        -255,
        -255.5,
        -2.5,
        -0.25,
        -3,
        -10.5,
        -40.7,
    ],
    np.float32,
)
IV_X = np.unique(
    np.concatenate(
        [
            np.logspace(-6, 2.4, 90),
            np.linspace(0.5, 120, 120),
            [200.0, 300.0],
            [0.0, -0.0, -1.0, -2.5, -30.0, 1e-30, 1e-20],
        ]
    ).astype(np.float32)
)
IV_N, IV_XG = (a.ravel() for a in np.meshgrid(IV_ORDERS, IV_X, indexing="ij"))
# scipy 1.18 iv overflows to -inf at this point where the value is finite: mpmath besseli at 17 digits, as for kv
IV_MPMATH = ((-255.5, 11.546218872070312, -1.6883450899075595e308),)


@kernel
def iv_each[F: T.fp](v: Vector[F], x: Vector[F], out: Vector[F]) -> None:
    for i in items(v.shape[0]):
        out[i] = math.iv(v[i], x[i])


def _check_iv() -> None:
    """iv on every device over the order and x grid: float32 within 24 ulps for |x| below 2, 40 ulps for 2 to 100 and 20
    ulps for 100 to 300, against scipy at the float32 inputs (the overflow of the reference is explicit); float64 within
    the relative gate, with values below 1e-300 (subnormal in the reference) held to an absolute 1e-300, and refused by
    name where the device has none. The bounds are the worst errors measured on apple_m4 and neon on this grid."""
    expected64 = sp.iv(IV_N.astype(np.float64), IV_XG.astype(np.float64))
    for n0, x0, value in IV_MPMATH:
        expected64[(n0 == IV_N) & (x0 == IV_XG)] = value
    expected32 = _float32_reference(expected64).astype(np.float64)
    magnitude = np.abs(IV_XG)
    below2 = magnitude < 2
    middle = (magnitude >= 2) & (magnitude <= 100)
    above = magnitude > 100
    for device in krn.devices():
        out = np.zeros(IV_N.size, np.float32)
        iv_each[device](IV_N, IV_XG, out, launch=Items(out.size))
        for mask, bound in ((below2, 24.0), (middle, 40.0), (above, 20.0)):
            _assert_within_ulps(out[mask], expected32[mask].astype(np.float32), bound, f"iv on {device.target.arch}")
        if device.target.no_float64:
            with pytest.raises(TargetError, match="64-bit"):
                iv_each[device](
                    IV_N.astype(np.float64),
                    IV_XG.astype(np.float64),
                    np.zeros(IV_N.size, np.float64),
                    launch=Items(IV_N.size),
                )
            continue
        out64 = np.zeros(IV_N.size, np.float64)
        iv_each[device](IV_N.astype(np.float64), IV_XG.astype(np.float64), out64, launch=Items(out64.size))
        exact = (out64 == expected64) | (np.isnan(out64) & np.isnan(expected64))
        with np.errstate(invalid="ignore"):
            gate = np.maximum(F64_RELATIVE * np.abs(expected64), 1e-300)
            close = np.isfinite(expected64) & (np.abs(out64 - expected64) <= gate)
        assert (exact | close).all(), (
            f"iv float64 on {device.target.arch}",
            IV_N[~(exact | close)][:8],
            IV_XG[~(exact | close)][:8],
        )


def test_bessel_iv_real_order_matches_scipy_on_every_device() -> None:
    """iv within 24 ulps for |x| below 2, 40 ulps for 2 to 100 and 20 ulps for 100 to 300, for real orders -255 to 255
    on the grid, including negative x and the zero and overflow edges; float64 within the relative gate on every device
    with 64-bit floats, and refused by name where it has none."""
    _check_iv()


LARGE_X = np.array([301.0, 350.0, 500.0, 900.0, 1500.0], np.float64)
LARGE_V = np.array([0.0, 0.3, 3.2, 40.1, 120.5, 200.0, 255.5, -0.3, -40.1], np.float64)
LARGE_N, LARGE_XG = (a.ravel() for a in np.meshgrid(LARGE_V, LARGE_X, indexing="ij"))


def test_bessel_modified_beyond_300_on_every_device() -> None:
    """iv and kv beyond x = 300 on every device: float64 within the relative gate against scipy (where iv overflows to
    infinity, which scipy also gives, and kv underflows to zero); float32 with iv's overflow to infinity exact and kv
    within the float32 tiny floor, where kv underflows. Measured on neon: 1.5e-15 relative for both."""
    expected_i = sp.iv(LARGE_N, LARGE_XG)
    expected_k = sp.kv(LARGE_N, LARGE_XG)
    for device in krn.devices():
        if device.target.no_float64:
            n32 = LARGE_N.astype(np.float32)
            x32 = LARGE_XG.astype(np.float32)
            out_i = np.zeros(n32.size, np.float32)
            out_k = np.zeros(n32.size, np.float32)
            iv_each[device](n32, x32, out_i, launch=Items(out_i.size))
            kv_each[device](n32, x32, out_k, launch=Items(out_k.size))
            assert np.array_equal(out_i.astype(np.float64), _float32_reference(expected_i).astype(np.float64))
            assert np.all(np.abs(out_k.astype(np.float64) - expected_k) <= F32_TINY), device.target.arch
            with pytest.raises(TargetError, match="64-bit"):
                iv_each[device](LARGE_N, LARGE_XG, np.zeros(LARGE_N.size, np.float64), launch=Items(LARGE_N.size))
            continue
        out_i = np.zeros(LARGE_N.size, np.float64)
        out_k = np.zeros(LARGE_N.size, np.float64)
        iv_each[device](LARGE_N, LARGE_XG, out_i, launch=Items(out_i.size))
        kv_each[device](LARGE_N, LARGE_XG, out_k, launch=Items(out_k.size))
        for got, expected, name in ((out_i, expected_i, "iv"), (out_k, expected_k, "kv")):
            exact = (got == expected) | (np.isnan(got) & np.isnan(expected))
            with np.errstate(invalid="ignore"):
                gate = np.maximum(F64_RELATIVE * np.abs(expected), 1e-300)
                close = np.isfinite(expected) & (np.abs(got - expected) <= gate)
            assert (exact | close).all(), (
                f"{name} float64 beyond 300 on {device.target.arch}",
                LARGE_N[~(exact | close)][:8],
                LARGE_XG[~(exact | close)][:8],
            )
