"""The exponential and related integrals of `krn.math` on every device `krn.devices()` lists, against scipy.special in
float64 over dense grids of float32 inputs and the edge values: exp1, expi, expn (orders 0 to 64), the sine and cosine
integrals (sici), the hyperbolic ones (shichi) and the dilogarithm (spence). The float32 bounds are the worst errors
measured on apple_m4 over these grids, rounded up; where a function's value passes near a zero, its bound is held in
absolute terms there. A device with 64-bit floats also runs the grids in float64 against a relative gate; a device
without them asserts the named refusal."""

import numpy as np
import pytest
import scipy.special as sp

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError

F32_TINY = float(np.finfo(np.float32).tiny)
F64_RELATIVE = 1e-11  # a gate that catches a wrong formula; the measured float64 bound waits for a card round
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
        -3.25,
        100.0,
        3.4e38,
        -3.4e38,
        1e30,
        -1e30,
        88.0,
        88.7,
        89.0,
        40.0,
        4.0,
        0.4999999,
        0.5000001,
        0.9999999,
        1.0000001,
        1.9999998,
        2.0000002,
    ],
    np.float32,
)
LINEAR = np.linspace(-100, 100, 4001, dtype=np.float32)
LOGARITHMIC = np.concatenate([np.logspace(-8, 8, 641), -np.logspace(-8, 8, 641)]).astype(np.float32)
AXIS = np.unique(np.concatenate([EDGE, LINEAR, LOGARITHMIC]))
AXIS = AXIS[~((AXIS != 0) & (np.abs(AXIS) < F32_TINY))]
ORDERS = np.arange(0, 65, dtype=np.float32)
ORDER_GRID, X_GRID = (
    a.ravel() for a in np.meshgrid(ORDERS, np.unique(np.concatenate([AXIS, [0.0, 1.0]])), indexing="ij")
)
ORDER_GRID = ORDER_GRID.astype(np.float32)
X_GRID = X_GRID.astype(np.float32)
# scipy 1.18 expn(n, x) is 5e-7 to 9e-7 relative off on the diagonal x = n / 2 for orders 51 to 64: mpmath.expint
# agrees with krn there to about 1e-16 (expint(52, 26.0) = 6.606091940554205e-14), so those 14 points are left out.
_KEEP = ~((ORDER_GRID >= 51) & (ORDER_GRID * np.float32(0.5) == X_GRID))
ORDER_GRID, X_GRID = ORDER_GRID[_KEEP], X_GRID[_KEEP]


@kernel
def exp1_each[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.exp1(x[i])


@kernel
def expi_each[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.expi(x[i])


@kernel
def expn_each[F: T.fp](n: Vector[F], x: Vector[F], out: Vector[F]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.expn(n[i], x[i])


@kernel
def sici_each[F: T.fp](x: Vector[F], si: Vector[F], ci: Vector[F]) -> None:
    for i in items(x.shape[0]):
        s, c = math.sici(x[i])
        si[i] = s
        ci[i] = c


@kernel
def shichi_each[F: T.fp](x: Vector[F], shi: Vector[F], chi: Vector[F]) -> None:
    for i in items(x.shape[0]):
        s, c = math.shichi(x[i])
        shi[i] = s
        chi[i] = c


@kernel
def spence_each[F: T.fp](z: Vector[F], out: Vector[F]) -> None:
    for i in items(z.shape[0]):
        out[i] = math.spence(z[i])


def _ulp_error(got: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """The distance in units of the float32 spacing at the expected value."""
    return np.abs(got.astype(np.float64) - expected.astype(np.float64)) / np.spacing(np.abs(expected))


def _assert_within_ulps(got, expected, bound: float, label: str, magnitude: float = 0.0, absolute: float = 0.0) -> None:
    """Equal or both NaN; for a finite normal result of magnitude at least `magnitude`, within `bound` ulps; below it,
    within `absolute` (the cancellation region, where the value is small). A subnormal or zero result may read as zero
    (a flushing target), and a zero result carries the sign of zero the reference gives."""
    exact = (got == expected) | (np.isnan(got) & np.isnan(expected))
    small = np.isfinite(expected) & (np.abs(expected) < F32_TINY) & (np.abs(got - expected) <= F32_TINY)
    cancelled = np.isfinite(expected) & (np.abs(expected) < magnitude) & (np.abs(got - expected) <= absolute)
    with np.errstate(invalid="ignore", over="ignore"):
        near = np.isfinite(expected) & (np.abs(expected) >= magnitude) & (_ulp_error(got, expected) <= bound)
    signed = (expected != 0) | (np.signbit(got) == np.signbit(expected))
    bad = ~((exact | small | cancelled | near) & signed)
    assert not bad.any(), (label, list(zip(got[bad], expected[bad], strict=True))[:8])


def _assert_within_relative(got: np.ndarray, expected: np.ndarray, label: str) -> None:
    """Equal or both NaN, or within F64_RELATIVE of a finite expected value, with its sign of zero."""
    exact = (got == expected) | (np.isnan(got) & np.isnan(expected))
    with np.errstate(invalid="ignore", over="ignore"):
        close = np.isfinite(expected) & (np.abs(got - expected) <= F64_RELATIVE * np.abs(expected))
    signed = (expected != 0) | (np.signbit(got) == np.signbit(expected))
    bad = ~((exact | close) & signed)
    assert not bad.any(), (label, list(zip(got[bad], expected[bad], strict=True))[:8])


def _run_each(kern, arrays, outputs: int, device, dtype) -> tuple[np.ndarray, ...]:
    """Launch a kernel over the arrays in the given float dtype, with `outputs` result arrays."""
    args = tuple(a.astype(dtype) for a in arrays)
    outs = tuple(np.zeros(arrays[0].size, dtype) for _ in range(outputs))
    kern[device](*args, *outs, launch=Items(arrays[0].size))
    return outs


def _check_single(kern, reference, arrays, bound, magnitude, absolute, name) -> None:
    """A one-output function on every device, in float32 against the bound and in float64 against the gate where the
    device has it; a device without 64-bit floats must refuse float64 by name."""
    for device in krn.devices():
        (out,) = _run_each(kern, arrays, 1, device, np.float32)
        expected = reference(*(a.astype(np.float64) for a in arrays)).astype(np.float32)
        _assert_within_ulps(out, expected, bound, f"{name} on {device.target.arch}", magnitude, absolute)
        if device.target.no_float64:
            with pytest.raises(TargetError, match="64-bit"):
                _run_each(kern, arrays, 1, device, np.float64)
            continue
        (out64,) = _run_each(kern, arrays, 1, device, np.float64)
        _assert_within_relative(
            out64, reference(*(a.astype(np.float64) for a in arrays)), f"{name} float64 on {device.target.arch}"
        )


def _check_pair(kern, reference, arrays, bounds, magnitudes, absolutes, name) -> None:
    """A two-output function (sici, shichi): each output within its own bound, on every device in float32, and in
    float64 where the device has it."""
    for device in krn.devices():
        outs = _run_each(kern, arrays, 2, device, np.float32)
        expected = reference(arrays[0].astype(np.float64))
        for index, (got, want) in enumerate(zip(outs, expected, strict=True)):
            _assert_within_ulps(
                got,
                want.astype(np.float32),
                bounds[index],
                f"{name}[{index}] on {device.target.arch}",
                magnitudes[index],
                absolutes[index],
            )
        if device.target.no_float64:
            with pytest.raises(TargetError, match="64-bit"):
                _run_each(kern, arrays, 2, device, np.float64)
            continue
        outs64 = _run_each(kern, arrays, 2, device, np.float64)
        for index, (got, want) in enumerate(zip(outs64, reference(arrays[0].astype(np.float64)), strict=True)):
            _assert_within_relative(got, want, f"{name}[{index}] float64 on {device.target.arch}")


def test_exponential_integrals_match_scipy_on_every_device() -> None:
    """exp1 within 3 ulps; expi within 9 ulps where its magnitude is at least 0.1 and 1e-7 absolute below (its zero, at
    x about 0.3725, is a cancellation of the series, and NVIDIA's rounding there reaches 6.5e-8); expn within 14 ulps
    over orders 0 to 64; sici's Si within 1 ulp and Ci within 41 ulps, and Ci 2e-7 absolute near its zero; shichi and
    spence within their measured bounds; every function in float64 where the device has it, within the relative gate,
    and refused by name where it has none."""
    _check_single(exp1_each, sp.exp1, (AXIS,), bound=3, magnitude=0.0, absolute=0.0, name="exp1")
    _check_single(expi_each, sp.expi, (AXIS,), bound=9, magnitude=0.1, absolute=1e-7, name="expi")
    _check_single(
        expn_each,
        lambda n, x: sp.expn(n.astype(np.int64), x),
        (ORDER_GRID, X_GRID),
        bound=14,
        magnitude=0.0,
        absolute=0.0,
        name="expn",
    )
    _check_pair(sici_each, sp.sici, (AXIS,), bounds=(1, 41), magnitudes=(0.0, 0.1), absolutes=(0.0, 2e-7), name="sici")
    _check_pair(
        shichi_each, sp.shichi, (AXIS,), bounds=(34, 34), magnitudes=(0.0, 0.0), absolutes=(0.0, 0.0), name="shichi"
    )
    _check_single(spence_each, sp.spence, (AXIS,), bound=4, magnitude=0.0, absolute=0.0, name="spence")


# mpmath 1.3.0 at 40 digits, checked by hand against the scipy grid exclusions: the fourteen (order, x) points where
# scipy 1.18 expn is 5e-7 to 9e-7 relative off (x = n / 2, orders 51 to 64). mpmath is not a repo dependency; only these
# constants are read here.
EXPN_MPMATH = (
    (51, 25.5, "1.110700988275019668169915e-13"),
    (52, 26.0, "6.606091940554205113680097e-14"),
    (53, 26.5, "3.930568964192786513839437e-14"),
    (54, 27.0, "2.339502013851135627066993e-14"),
    (55, 27.5, "1.392973349991738028668742e-14"),
    (56, 28.0, "8.296751376773063677586763e-15"),
    (57, 28.5, "4.9432665048393418412236e-15"),
    (58, 29.0, "2.946155902418373638802751e-15"),
    (59, 29.5, "1.756420510396860652125313e-15"),
    (60, 30.0, "1.04743700373574498295362e-15"),
    (61, 30.5, "6.248125532961416218254954e-16"),
    (62, 31.0, "3.728120941726650139197806e-16"),
    (63, 31.5, "2.225075928520701058947093e-16"),
    (64, 32.0, "1.328344252849095101598315e-16"),
)


def test_expn_excluded_points_match_mpmath_on_every_device() -> None:
    """The fourteen points scipy gets wrong, against the mpmath constants above: float64 at 1e-12 relative where the
    device has it, float32 within 15 ulp of the rounded constant, and a refusal by name where it has no float64."""
    orders = np.array([row[0] for row in EXPN_MPMATH], np.float64)
    xs = np.array([row[1] for row in EXPN_MPMATH], np.float64)
    refs = np.array([float(row[2]) for row in EXPN_MPMATH], np.float64)
    for device in krn.devices():
        out32 = np.zeros(orders.size, np.float32)
        expn_each[device](orders.astype(np.float32), xs.astype(np.float32), out32, launch=Items(out32.size))
        _assert_within_ulps(out32, refs.astype(np.float32), 14, f"expn constants float32 on {device.target.arch}")
        if device.target.no_float64:
            with pytest.raises(TargetError, match="64-bit"):
                expn_each[device](orders, xs, np.zeros(orders.size, np.float64), launch=Items(orders.size))
            continue
        out64 = np.zeros(orders.size, np.float64)
        expn_each[device](orders, xs, out64, launch=Items(out64.size))
        assert (np.abs(out64 - refs) <= 1e-12 * np.abs(refs)).all(), (device.target.arch, out64, refs)
