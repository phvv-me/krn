"""The Airy functions of `krn.math` on every device `krn.devices()` lists, against scipy.special in float64 over a dense
grid of float32 inputs and the edge values: airy (Ai, Ai', Bi, Bi'), airye (the exponentially scaled values) and
airy_ai. The bounds are the worst errors measured on apple_m4 (float32) and neon (float64), rounded up, by region of x
(see the docstrings of `krn.math.airy`). For -9.5 < x < -2 the functions are the Bessel functions of order 1/3 and
2/3 of zeta (`krn.math.jv`), checked here with the band's own bounds. scipy returns NaN at plus and minus infinity,
where the limits are 0, 0, inf, inf (Bi, Bi' at +inf) and NaN at -infinity; the test checks those limits, a deviation
from scipy made on purpose. scipy's airye returns NaN for Ai and Ai' below zero, so the negative reference is airy's own
values.
A device with 64-bit floats also runs the grid in float64; a device without them asserts the named refusal."""

import numpy as np
import pytest
import scipy.special as sp

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError

F64_ABSOLUTE_FAR = (
    1e-9  # below -1000: scipy's own error there is 3.3e-10 (mpmath: krn within 1e-15 at the checked points)
)
F64_ABSOLUTE_MID = 3e-11  # -1000 to -100: scipy's own error there is 7.6e-12
F64_ABSOLUTE_NEAR = 1e-12  # -100 to -9.5: the 2.5e-13 measured on neon against scipy
F64_ABSOLUTE_BAND = 1e-13  # -9.5 to -2, the 6e-15 measured on neon against scipy
F64_ABSOLUTE_CENTRE = 2e-15  # -2 to 0.5
F64_RELATIVE = 1e-13  # above 0.5, the 6.4e-14 measured on neon
F32_ABSOLUTE_BAND = 1e-5  # -9.5 to -2, the 3.3e-6 measured on apple_m4 against scipy (the derivative)
F32_TINY = float(np.finfo(np.float32).tiny)
F32_MAX = float(np.finfo(np.float32).max)
GRID = np.unique(
    np.concatenate(
        [
            np.linspace(-12.0, 12.0, 2401),
            np.geomspace(1e-6, 1e3, 300),
            -np.geomspace(1e-6, 1e4, 300),
            [0.5, -2.0, -9.5, 9.5, -100.0, -1000.0, 100.0],
        ]
    )
)
AXIS = GRID.astype(np.float32)


@kernel
def airy_each[F: T.fp](x: Vector[F], ai: Vector[F], aip: Vector[F], bi: Vector[F], bip: Vector[F]) -> None:
    for i in items(x.shape[0]):
        a, ap, b, bp = math.airy(x[i])
        ai[i] = a
        aip[i] = ap
        bi[i] = b
        bip[i] = bp


@kernel
def airye_each[F: T.fp](x: Vector[F], ai: Vector[F], aip: Vector[F], bi: Vector[F], bip: Vector[F]) -> None:
    for i in items(x.shape[0]):
        a, ap, b, bp = math.airye(x[i])
        ai[i] = a
        aip[i] = ap
        bi[i] = b
        bip[i] = bp


@kernel
def airy_ai_each[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.airy_ai(x[i])


def _reference(x64: np.ndarray, scaled: bool) -> tuple[np.ndarray, ...]:
    """scipy's four values; for the scaled form, airye above zero and airy below (airye is NaN for Ai and Ai' there)."""
    unscaled = sp.airy(x64)
    if not scaled:
        return unscaled
    scaled_values = sp.airye(x64)
    return tuple(np.where(x64 < 0, u, s) for u, s in zip(unscaled, scaled_values, strict=True))


def _float32_bound(x: np.ndarray, derivative: bool) -> tuple[np.ndarray, np.ndarray]:
    """The absolute and relative float32 bounds by region of x: absolute at most 0.5 (the value and its derivative
    differ), relative above it, with the float32 tiny as the absolute floor where the value underflows."""
    absolute = np.select(
        [x < -1e3, x < -100.0, x <= -9.5, x < -2.0, x <= 0.5],
        [
            np.where(derivative, 5e-6, 1e-7),
            np.where(derivative, 2e-6, 1e-7),
            np.where(derivative, 1e-6, 2e-7),
            F32_ABSOLUTE_BAND,
            5e-7,
        ],
        default=F32_TINY,
    )
    relative = np.where(x > 0.5, 1e-5, 0.0)
    return absolute, relative


def _float64_bound(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    absolute = np.select(
        [x < -1e3, x < -100.0, x <= -9.5, x < -2.0, x <= 0.5],
        [F64_ABSOLUTE_FAR, F64_ABSOLUTE_MID, F64_ABSOLUTE_NEAR, F64_ABSOLUTE_BAND, F64_ABSOLUTE_CENTRE],
        default=0.0,
    )
    relative = np.where(x > 0.5, F64_RELATIVE, 0.0)
    return absolute, relative


def _assert_within(x: np.ndarray, got: np.ndarray, want: np.ndarray, bounds, label: str) -> None:
    """Equal or both NaN, or within the larger of the absolute bound and the relative bound times |want|; an infinite
    want must be matched exactly."""
    absolute, relative = bounds
    got64 = got.astype(np.float64)
    exact = (got64 == want) | (np.isnan(got64) & np.isnan(want))
    with np.errstate(invalid="ignore", over="ignore"):
        close = np.isfinite(want) & (np.abs(got64 - want) <= np.maximum(absolute, relative * np.abs(want)))
    bad = ~(exact | close)
    assert not bad.any(), (label, list(zip(x[bad], got64[bad], want[bad], strict=True))[:8])


def _run(kern, device, x: np.ndarray, dtype) -> tuple[np.ndarray, ...]:
    outs = tuple(np.zeros(x.size, dtype) for _ in range(4))
    kern[device](x.astype(dtype), *outs, launch=Items(x.size))
    return outs


def _checked_grid(scaled: bool, dtype) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """The grid as float64 and scipy's values at it, rounded to `dtype` (float32 overflow to infinity), with the points
    scipy leaves NaN (its overflow past float64) dropped."""
    x64 = AXIS.astype(np.float64)
    want = _reference(x64, scaled)
    keep = np.all([np.isfinite(w) | np.isposinf(w) for w in want], axis=0)
    x64 = x64[keep]
    want = tuple(w[keep] for w in want)
    if dtype == np.float32:
        want = tuple(
            np.where(np.abs(w) > F32_MAX, np.sign(w) * np.inf, w).astype(np.float32).astype(np.float64) for w in want
        )
    return x64, want


@pytest.mark.parametrize("scaled", [False, True], ids=["airy", "airye"])
def test_airy_functions_on_every_device(scaled: bool) -> None:
    name = "airye" if scaled else "airy"
    kern = airye_each if scaled else airy_each
    for device in krn.devices():
        arch = device.target.arch
        x64, want = _checked_grid(scaled, np.float32)
        got = _run(kern, device, x64.astype(np.float32), np.float32)
        for index, component in enumerate(("Ai", "Aip", "Bi", "Bip")):
            bounds = _float32_bound(x64, derivative=component in ("Aip", "Bip"))
            _assert_within(x64, got[index], want[index], bounds, f"{name} {component} float32 on {arch}")
        if device.target.no_float64:
            with pytest.raises(TargetError, match="64-bit"):
                _run(kern, device, x64, np.float64)
            continue
        x64, want = _checked_grid(scaled, np.float64)
        got = _run(kern, device, x64, np.float64)
        for index, component in enumerate(("Ai", "Aip", "Bi", "Bip")):
            _assert_within(x64, got[index], want[index], _float64_bound(x64), f"{name} {component} float64 on {arch}")


def test_airy_ai_matches_airy_on_every_device() -> None:
    for device in krn.devices():
        dtype = np.float32 if device.target.no_float64 else np.float64
        x64, want = _checked_grid(False, dtype)
        out = np.zeros(x64.size, dtype)
        airy_ai_each[device](x64.astype(dtype), out, launch=Items(x64.size))
        bounds = _float32_bound(x64, derivative=False) if dtype == np.float32 else _float64_bound(x64)
        _assert_within(x64, out, want[0], bounds, f"airy_ai on {device.target.arch}")


def test_airy_edges_on_every_device() -> None:
    x = np.array([np.inf, -np.inf, np.nan, 0.0, -3.0, -5.0, 200.0, -200.0], np.float64)
    for device in krn.devices():
        dtype = np.float32 if device.target.no_float64 else np.float64
        outs = _run(airy_each, device, x, dtype)
        ai, aip, bi, bip = (o.astype(np.float64) for o in outs)
        assert (ai[0], aip[0]) == (0.0, 0.0) and bi[0] == np.inf and bip[0] == np.inf
        assert np.isnan(outs[0][1]) and np.isnan(outs[1][1]) and np.isnan(outs[2][1]) and np.isnan(outs[3][1])
        assert np.isnan(ai[1]) and np.isnan(bi[1]) and np.isnan(ai[2]) and np.isnan(bip[2])
        bound = F32_ABSOLUTE_BAND if dtype == np.float32 else F64_ABSOLUTE_BAND
        for index, point in ((4, -3.0), (5, -5.0)):
            want = sp.airy(point)
            for component, reference in zip(outs, want, strict=True):
                assert abs(float(component[index]) - reference) <= bound, (point, component[index], reference)
        assert bi[6] == np.inf and bip[6] == np.inf and ai[6] == 0.0 and aip[6] == 0.0
        assert abs(ai[3] - 0.3550280538878172) <= 1e-7 and abs(bi[3] - 0.6149266274460007) <= 1e-6
