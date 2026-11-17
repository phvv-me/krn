"""The information, divergence, robust-loss and Box-Cox functions of `krn.math` on every device `krn.devices()` lists,
against scipy.special in float64 over a dense grid of float32 inputs and the edge values (NaN, infinities, signed zeros,
the largest magnitudes). The float32 bounds are the worst errors measured on apple_m4 over this grid, rounded up. A
device with 64-bit floats runs the same grid in float64 against a relative gate; a device without them asserts the
named refusal."""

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
    ],
    np.float32,
)


def _normal_or_zero(values: np.ndarray) -> np.ndarray:
    """Drop the subnormal inputs: a flushing target reads them as zero, so they are not part of the comparison."""
    values = np.asarray(values, np.float32)
    return values[~((values != 0) & (np.abs(values) < F32_TINY))]


LINEAR = np.linspace(-10, 10, 801, dtype=np.float32)
LOGARITHMIC = np.concatenate([np.logspace(-8, 8, 321), -np.logspace(-8, 8, 321)]).astype(np.float32)
AXIS = _normal_or_zero(np.unique(np.concatenate([EDGE, LINEAR, LOGARITHMIC])))
PAIR_X, PAIR_Y = (a.ravel() for a in np.meshgrid(AXIS, AXIS, indexing="ij"))
HUBER_DELTA = _normal_or_zero(np.unique(np.concatenate([EDGE, np.linspace(0, 6, 121, dtype=np.float32)])))
HUBER_X, HUBER_Y = (a.ravel() for a in np.meshgrid(HUBER_DELTA, AXIS, indexing="ij"))
BOX_X = _normal_or_zero(
    np.unique(np.concatenate([EDGE, np.linspace(-1, 6, 351, dtype=np.float32), np.logspace(-8, 8, 161)]))
)
BOX_LMBDA = _normal_or_zero(
    np.unique(
        np.concatenate(
            [EDGE, np.linspace(-3, 3, 241, dtype=np.float32), np.logspace(-8, 8, 81), -np.logspace(-8, 8, 81)]
        )
    )
)
BOX_X_GRID, BOX_LMBDA_GRID = (a.ravel() for a in np.meshgrid(BOX_X, BOX_LMBDA, indexing="ij"))


@kernel
def xlogy_each[F: T.fp](x: Vector[F], y: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.xlogy(x[i], y[i])


@kernel
def xlog1py_each[F: T.fp](x: Vector[F], y: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.xlog1py(x[i], y[i])


@kernel
def entr_each[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.entr(x[i])


@kernel
def exprel_each[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.exprel(x[i])


@kernel
def rel_entr_each[F: T.fp](x: Vector[F], y: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.rel_entr(x[i], y[i])


@kernel
def kl_div_each[F: T.fp](x: Vector[F], y: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.kl_div(x[i], y[i])


@kernel
def huber_each[F: T.fp](delta: Vector[F], r: Vector[F], out: Vector[F]) -> None:
    for i in items(delta.shape[0]):
        out[i] = math.huber(delta[i], r[i])


@kernel
def pseudo_huber_each[F: T.fp](delta: Vector[F], r: Vector[F], out: Vector[F]) -> None:
    for i in items(delta.shape[0]):
        out[i] = math.pseudo_huber(delta[i], r[i])


@kernel
def boxcox_each[F: T.fp](x: Vector[F], lmbda: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.boxcox(x[i], lmbda[i])


@kernel
def boxcox1p_each[F: T.fp](x: Vector[F], lmbda: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.boxcox1p(x[i], lmbda[i])


@kernel
def inv_boxcox_each[F: T.fp](y: Vector[F], lmbda: Vector[F], out: Vector[F]) -> None:
    for i in items(y.shape[0]):
        out[i] = math.inv_boxcox(y[i], lmbda[i])


@kernel
def inv_boxcox1p_each[F: T.fp](y: Vector[F], lmbda: Vector[F], out: Vector[F]) -> None:
    for i in items(y.shape[0]):
        out[i] = math.inv_boxcox1p(y[i], lmbda[i])


def _ulp_error(got: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """The distance in units of the float32 spacing at the expected value."""
    return np.abs(got.astype(np.float64) - expected.astype(np.float64)) / np.spacing(np.abs(expected))


def _assert_within_ulps(got: np.ndarray, expected: np.ndarray, bound: float, label: str) -> None:
    """Equal or both NaN, or within `bound` ulps for a finite normal result; a subnormal or zero result may read as zero
    (a flushing target) or as its own value, and a zero result carries the sign of zero the reference gives."""
    exact = (got == expected) | (np.isnan(got) & np.isnan(expected))
    small = np.isfinite(expected) & (np.abs(expected) < F32_TINY) & (np.abs(got - expected) <= F32_TINY)
    with np.errstate(invalid="ignore", over="ignore"):
        near = (
            np.isfinite(expected)
            & (expected != 0)
            & (np.abs(expected) >= F32_TINY)
            & (_ulp_error(got, expected) <= bound)
        )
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


def _check(
    kern, reference, arrays: tuple[np.ndarray, ...], bound: float, name: str, f64_keep: np.ndarray | None = None
) -> None:
    """Run the float32 kernel on every device over the arrays and compare each result with the float64 reference. A
    device with 64-bit floats also runs the float64 grid, on the points `f64_keep` selects where given, since there
    the float64 reference itself is inaccurate; a device without them must refuse it by name."""
    for device in krn.devices():
        out = np.zeros(arrays[0].size, np.float32)
        kern[device](*arrays, out, launch=Items(out.size))
        expected = reference(*(a.astype(np.float64) for a in arrays)).astype(np.float32)
        _assert_within_ulps(out, expected, bound, f"{name} on {device.target.arch}")
        arrays64 = tuple(a.astype(np.float64) for a in arrays)
        if device.target.no_float64:
            with pytest.raises(TargetError, match="64-bit"):
                kern[device](*arrays64, np.zeros(out.size, np.float64), launch=Items(out.size))
            continue
        out64 = np.zeros(out.size, np.float64)
        kern[device](*arrays64, out64, launch=Items(out.size))
        keep = slice(None) if f64_keep is None else f64_keep
        _assert_within_relative(out64[keep], reference(*arrays64)[keep], f"{name} float64 on {device.target.arch}")


def test_information_functions_match_scipy_on_every_device() -> None:
    """Each function within its measured float32 bound (ulps) of scipy.special over its grid, and in float64 where the
    device has it, within the relative gate."""
    _check(xlogy_each, sp.xlogy, (PAIR_X, PAIR_Y), bound=3, name="xlogy")
    _check(xlog1py_each, sp.xlog1py, (PAIR_X, PAIR_Y), bound=4, name="xlog1py")
    _check(entr_each, sp.entr, (AXIS,), bound=2, name="entr")
    _check(exprel_each, sp.exprel, (AXIS,), bound=3, name="exprel")
    _check(rel_entr_each, sp.rel_entr, (PAIR_X, PAIR_Y), bound=4, name="rel_entr")
    # scipy's float64 kl_div rounds log(x/y) to an absolute eps, which near x = y costs about 1e-11 relative: mpmath
    # agrees with krn to 1e-16 at x = 0.025118864315095822, y = 0.025000000000000355 (scipy is 1e-11 off), so
    # the float64
    # gate holds where scipy is accurate: |x - y| >= 0.1 y for positive pairs. The float32 bound covers every pair.
    _check(
        kl_div_each,
        sp.kl_div,
        (PAIR_X, PAIR_Y),
        bound=12,
        name="kl_div",
        f64_keep=~((PAIR_X > 0) & (PAIR_Y > 0) & (np.abs(PAIR_X - PAIR_Y) < 0.1 * PAIR_Y)),
    )
    _check(huber_each, sp.huber, (HUBER_X, HUBER_Y), bound=1, name="huber")
    _check(pseudo_huber_each, sp.pseudo_huber, (HUBER_X, HUBER_Y), bound=3, name="pseudo_huber")
    _check(boxcox_each, sp.boxcox, (BOX_X_GRID, BOX_LMBDA_GRID), bound=198, name="boxcox")
    _check(boxcox1p_each, sp.boxcox1p, (BOX_X_GRID, BOX_LMBDA_GRID), bound=223, name="boxcox1p")
    _check(inv_boxcox_each, sp.inv_boxcox, (BOX_X_GRID, BOX_LMBDA_GRID), bound=250, name="inv_boxcox")
    _check(inv_boxcox1p_each, sp.inv_boxcox1p, (BOX_X_GRID, BOX_LMBDA_GRID), bound=250, name="inv_boxcox1p")


# mpmath 1.3.0 at 40 digits: near-equal positive pairs of the kl_div grid (|x - y| < 0.1 y), where scipy float64 rounds
# log(x/y) to an absolute eps and is about 1e-11 relative off; the constants are the checked references for them.
KL_MPMATH = (
    (1.0000000031710769e-30, 1.0000000031710769e-30, "0.0"),
    (1.1220184564590454, 1.100000023841858, "0.0002189129872563103851319493"),
    (1.875, 1.9249999523162842, "0.000655045666387360916600674"),
    (2.450000047683716, 2.5999999046325684, "0.004412611511045331883132437"),
    (2.924999952316284, 2.950000047683716, "0.0001062335312893602378766457"),
    (3.3499999046325684, 3.2249999046325684, "0.002391775293788533439910645"),
    (3.7249999046325684, 3.5999999046325684, "0.002145448782424993017308943"),
    (4.050000190734863, 4.449999809265137, "0.0185417438987346431200605"),
    (4.400000095367432, 4.25, "0.002616458454589690682457117"),
    (4.675000190734863, 5.150000095367432, "0.02261168504298153924264985"),
    (4.974999904632568, 5.349999904632568, "0.01346082851647025912005638"),
    (5.25, 4.849999904632568, "0.01605920904959408397818995"),
    (5.5, 5.775000095367432, "0.00665410160943100168571846"),
    (5.75, 5.349999904632568, "0.01459394706300355598945994"),
    (5.974999904632568, 6.5, "0.02179698550466071244303797"),
    (6.224999904632568, 6.099999904632568, "0.001272078062376934227365905"),
    (6.425000190734863, 6.574999809265137, "0.00172417995652620927012164"),
    (6.650000095367432, 6.525000095367432, "0.001189744685108362805625596"),
    (6.849999904632568, 7.5, "0.02901758600877871491294006"),
    (7.074999809265137, 6.875, "0.002881279365442077511219794"),
    (7.25, 7.300000190734863, "0.0001716264701308816001224916"),
    (7.449999809265137, 7.324999809265137, "0.001060537315571620818606664"),
    (7.650000095367432, 7.025000095367432, "0.02701280917611832427987918"),
    (7.824999809265137, 7.949999809265137, "0.0009878957456421299482883776"),
    (7.974999904632568, 8.824999809265137, "0.04231628195355379003809732"),
    (8.175000190734863, 7.699999809265137, "0.01435869445965926209610194"),
    (8.350000381469727, 7.949999809265137, "0.009898273463915035935471506"),
    (8.524999618530273, 7.943282127380371, "0.02079898290713957615993225"),
    (8.675000190734863, 9.350000381469727, "0.02497343671524146610796733"),
    (8.850000381469727, 9.050000190734863, "0.002226402266149373169143057"),
    (9.0, 8.524999618530273, "0.01299400875467052195963098"),
    (9.149999618530273, 9.925000190734863, "0.03107807824299325770935864"),
    (9.350000381469727, 9.125, "0.002751459121594710704344971"),
    (9.550000190734863, 9.699999809265137, "0.001165812868479396194644706"),
    (9.800000190734863, 9.475000381469727, "0.005511213486697536922004038"),
    (3.3999999521443642e38, 3.3999999521443642e38, "0.0"),
)


def test_kl_div_near_equal_pairs_match_mpmath_on_every_device() -> None:
    """The near-equal pairs scipy float64 gets about 1e-11 wrong, against the mpmath constants above: float64 at 1e-12
    relative where the device has it, float32 within 12 ulp of the rounded constant, and a refusal by name where it has
    no float64."""
    xs = np.array([row[0] for row in KL_MPMATH], np.float64)
    ys = np.array([row[1] for row in KL_MPMATH], np.float64)
    refs = np.array([float(row[2]) for row in KL_MPMATH], np.float64)
    for device in krn.devices():
        out32 = np.zeros(xs.size, np.float32)
        kl_div_each[device](xs.astype(np.float32), ys.astype(np.float32), out32, launch=Items(out32.size))
        _assert_within_ulps(out32, refs.astype(np.float32), 12, f"kl_div constants float32 on {device.target.arch}")
        if device.target.no_float64:
            with pytest.raises(TargetError, match="64-bit"):
                kl_div_each[device](xs, ys, np.zeros(xs.size, np.float64), launch=Items(xs.size))
            continue
        out64 = np.zeros(xs.size, np.float64)
        kl_div_each[device](xs, ys, out64, launch=Items(out64.size))
        assert (np.abs(out64 - refs) <= 1e-12 * np.abs(refs)).all(), (device.target.arch, out64, refs)
