"""The log-gamma and regularized incomplete gamma and beta functions on every device `krn.devices()` lists, against
scipy.special in float64: a seeded grid over moderate parameters, and the special values (zero, infinity, the domain
edges). Float32 runs on every device that has a route; float64 runs where the target has FLOAT64, and a target that
lacks a portable route refuses the name, which the test asserts by name rather than by a number."""

import numpy as np
import pytest
from scipy import special as sp
from scipy.special._spfun_stats import multigammaln  # scipy.special exports it without a static name

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import Feature
from krn.profile import error_report


@kernel
def gammaln_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.gammaln(x[i])


@kernel
def gammainc_each(a: Vector[T.f32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.gammainc(a[i], x[i])


@kernel
def gammaincc_each(a: Vector[T.f32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.gammaincc(a[i], x[i])


@kernel
def betainc_each(a: Vector[T.f32], b: Vector[T.f32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.betainc(a[i], b[i], x[i])


@kernel
def betaincc_each(a: Vector[T.f32], b: Vector[T.f32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.betaincc(a[i], b[i], x[i])


def grid(low: float, high: float, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.exp(rng.uniform(np.log(low), np.log(high), n)).astype(np.float32)


def launched(device, kernel_fn, name: str, *arrays: np.ndarray) -> bool:
    """Launch over the first array. True when it ran; False when the target refuses `name` by name, which is checked to
    name the feature and its way out. No numeric result is claimed for a refused name."""
    try:
        kernel_fn[device](*arrays, launch=Items(arrays[0].size))
    except TargetError as error:
        assert name in str(error) and "Instead:" in str(error), str(error)
        return False
    return True


def within(actual: np.ndarray, expected: np.ndarray, label: str, rtol: float, atol: float) -> None:
    """Each finite reference within `rtol` of its size, or `atol` absolutely; NaN exactly where the reference is NaN."""
    report = error_report(actual, expected, rtol=rtol, atol=atol, name=label)
    assert report.passed, report


def test_gammaln_matches_scipy_on_every_device() -> None:
    x = np.concatenate([grid(0.05, 300.0, 2000, 1), np.array([0.5, 1.0, 2.0, 3.0, -0.5, -2.5, 300.0], np.float32)])
    for device in krn.devices():
        out = np.zeros_like(x)
        if launched(device, gammaln_each, "gammaln", x, out):
            within(out, sp.gammaln(x.astype(np.float64)).astype(np.float32), "gammaln", rtol=1e-5, atol=1.0)


def test_gammainc_and_gammaincc_match_scipy_on_every_device() -> None:
    a = grid(0.1, 100.0, 2000, 2)
    x = grid(1e-3, 300.0, 2000, 3)
    lower = sp.gammainc(a.astype(np.float64), x.astype(np.float64)).astype(np.float32)
    upper = sp.gammaincc(a.astype(np.float64), x.astype(np.float64)).astype(np.float32)
    for device in krn.devices():
        out = np.zeros_like(a)
        if launched(device, gammainc_each, "gammainc", a, x, out):
            within(out, lower, "gammainc", rtol=2e-5, atol=1e-3)
        if launched(device, gammaincc_each, "gammaincc", a, x, out):
            within(out, upper, "gammaincc", rtol=1e-4, atol=1e-3)


def test_betainc_and_betaincc_match_scipy_on_every_device() -> None:
    a = grid(0.1, 100.0, 2000, 4)
    b = grid(0.1, 100.0, 2000, 5)
    x = np.random.default_rng(6).uniform(0.0, 1.0, 2000).astype(np.float32)
    ref = (a.astype(np.float64), b.astype(np.float64), x.astype(np.float64))
    lower = sp.betainc(*ref).astype(np.float32)
    upper = sp.betaincc(*ref).astype(np.float32)
    for device in krn.devices():
        out = np.zeros_like(a)
        if launched(device, betainc_each, "betainc", a, b, x, out):
            within(out, lower, "betainc", rtol=1.5e-4, atol=1e-3)
        if launched(device, betaincc_each, "betaincc", a, b, x, out):
            within(out, upper, "betaincc", rtol=1e-4, atol=1e-3)


def test_special_values_match_scipy_on_every_device() -> None:
    a = np.array([0.0, 0.5, 1.0, 3.0, 50.0, 0.5, 2.0, -1.0, 1.0, 1.0], np.float32)
    x = np.array([1.0, 0.0, 2.0, 10.0, 300.0, np.inf, 0.0, 1.0, -1.0, 1.0], np.float32)
    for device in krn.devices():
        lower = np.zeros_like(a)
        if launched(device, gammainc_each, "gammainc", a, x, lower):
            within(
                lower,
                sp.gammainc(a.astype(np.float64), x.astype(np.float64)).astype(np.float32),
                "gammainc edges",
                rtol=2e-4,
                atol=1e-3,
            )
        upper = np.zeros_like(a)
        if launched(device, gammaincc_each, "gammaincc", a, x, upper):
            within(
                upper,
                sp.gammaincc(a.astype(np.float64), x.astype(np.float64)).astype(np.float32),
                "gammaincc edges",
                rtol=2e-4,
                atol=1e-3,
            )


@pytest.mark.parametrize("name", ["gammainc", "betainc"])
def test_float64_is_refused_by_name_where_the_target_lacks_it(name: str) -> None:
    kernel_fn, operands = (_f64_gammainc, 2) if name == "gammainc" else (_f64_betainc, 3)
    for device in krn.devices():
        if Feature.FLOAT64 in device.target.features:
            continue
        inputs = [np.ones(4, np.float64)] * operands
        with pytest.raises(TargetError, match=r"is not available on .*: f64 operands") as refused:
            kernel_fn[device](*inputs, np.zeros(4, np.float64), launch=Items(4))
        assert "Instead:" in str(refused.value), str(refused.value)


@kernel
def _f64_gammainc(a: Vector[T.f64], x: Vector[T.f64], out: Vector[T.f64]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.gammainc(a[i], x[i])


@kernel
def _f64_betainc(a: Vector[T.f64], b: Vector[T.f64], x: Vector[T.f64], out: Vector[T.f64]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.betainc(a[i], b[i], x[i])


@kernel
def gammaincinv_each(a: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.gammaincinv(a[i], y[i])


@kernel
def gammainccinv_each(a: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.gammainccinv(a[i], y[i])


@kernel
def betaincinv_each(a: Vector[T.f32], b: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.betaincinv(a[i], b[i], y[i])


@kernel
def betaln_each(a: Vector[T.f32], b: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.betaln(a[i], b[i])


@kernel
def beta_each(a: Vector[T.f32], b: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.beta(a[i], b[i])


@kernel
def gammasgn_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.gammasgn(x[i])


@kernel
def rgamma_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.rgamma(x[i])


@kernel
def poch_each(z: Vector[T.f32], m: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(z.shape[0]):
        out[i] = math.poch(z[i], m[i])


@kernel
def powm1_each(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.powm1(x[i], y[i])


@kernel
def binom_each(n: Vector[T.f32], k: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.binom(n[i], k[i])


@kernel
def multigammaln_each(a: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.multigammaln(a[i], 3)


@kernel
def agm_each(a: Vector[T.f32], b: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.agm(a[i], b[i])


def test_gamma_and_beta_inverses_match_scipy_on_every_device() -> None:
    a = grid(0.1, 50.0, 1000, 31)
    b = grid(0.1, 50.0, 1000, 32)
    y = np.random.default_rng(33).uniform(0.02, 0.98, 1000).astype(np.float32)
    f64 = (a.astype(np.float64), b.astype(np.float64), y.astype(np.float64))
    for device in krn.devices():
        out = np.zeros_like(a)
        if launched(device, gammaincinv_each, "gammaincinv", a, y, out):
            within(out, sp.gammaincinv(f64[0], f64[2]).astype(np.float32), "gammaincinv", rtol=4e-5, atol=1e-6)
        if launched(device, gammainccinv_each, "gammainccinv", a, y, out):
            within(out, sp.gammainccinv(f64[0], f64[2]).astype(np.float32), "gammainccinv", rtol=1e-4, atol=1e-6)
        if launched(device, betaincinv_each, "betaincinv", a, b, y, out):
            within(out, sp.betaincinv(f64[0], f64[1], f64[2]).astype(np.float32), "betaincinv", rtol=1.5e-3, atol=1e-6)


def test_beta_family_matches_scipy_on_every_device() -> None:
    a = grid(0.1, 50.0, 1000, 41)
    b = grid(0.1, 50.0, 1000, 42)
    x = grid(0.1, 20.0, 1000, 43)
    m = np.random.default_rng(44).uniform(-3.0, 3.0, 1000).astype(np.float32)
    n = np.floor(np.random.default_rng(45).uniform(0.0, 40.0, 1000)).astype(np.float32)
    k = np.floor(np.random.default_rng(46).uniform(-2.0, 45.0, 1000)).astype(np.float32)
    small = np.minimum(x, np.float32(40.0))  # keeps the rising factorials of poch within float32
    for device in krn.devices():
        out = np.zeros_like(a)
        if launched(device, betaln_each, "betaln", a, b, out):
            within(
                out,
                sp.betaln(a.astype(np.float64), b.astype(np.float64)).astype(np.float32),
                "betaln",
                rtol=2e-3,
                atol=2e-2,
            )
        if launched(device, beta_each, "beta", a, b, out):
            within(
                out,
                sp.beta(a.astype(np.float64), b.astype(np.float64)).astype(np.float32),
                "beta",
                rtol=2e-4,
                atol=1e-3,
            )
        if launched(device, poch_each, "poch", small, np.abs(m) + 0.1, out):
            within(
                out,
                sp.poch(small.astype(np.float64), (np.abs(m) + 0.1).astype(np.float64)).astype(np.float32),
                "poch",
                rtol=1e-4,
                atol=1e-3,
            )
        if launched(device, powm1_each, "powm1", a, m, out):
            within(
                out,
                sp.powm1(a.astype(np.float64), m.astype(np.float64)).astype(np.float32),
                "powm1",
                rtol=5e-6,
                atol=1e-6,
            )
        if launched(device, binom_each, "binom", n, k, out):
            within(
                out,
                sp.binom(n.astype(np.float64), k.astype(np.float64)).astype(np.float32),
                "binom",
                rtol=1e-4,
                atol=1.0,
            )
        if launched(device, agm_each, "agm", a, b, out):
            within(
                out, sp.agm(a.astype(np.float64), b.astype(np.float64)).astype(np.float32), "agm", rtol=1e-5, atol=1e-6
            )


def test_gammasgn_and_rgamma_match_scipy_on_every_device() -> None:
    x = np.random.default_rng(51).uniform(-6.0, 6.0, 2000).astype(np.float32)
    x = np.concatenate([x, np.array([0.0, -1.0, -2.0, 1.0, 0.5, -0.5, 100.0], np.float32)])
    for device in krn.devices():
        out = np.zeros_like(x)
        if launched(device, gammasgn_each, "gammasgn", x, out):
            expected = sp.gammasgn(x.astype(np.float64)).astype(np.float32)
            assert np.array_equal(out, expected, equal_nan=True), ("gammasgn", out[:8], expected[:8])
        if launched(device, rgamma_each, "rgamma", x, out):
            within(out, sp.rgamma(x.astype(np.float64)).astype(np.float32), "rgamma", rtol=2e-5, atol=1e-3)


def test_multigammaln_matches_scipy_on_every_device() -> None:
    a = np.exp(np.random.default_rng(61).uniform(np.log(1.1), np.log(60.0), 1000)).astype(np.float32)
    for device in krn.devices():
        out = np.zeros_like(a)
        if launched(device, multigammaln_each, "multigammaln", a, out):
            within(out, multigammaln(a.astype(np.float64), 3).astype(np.float32), "multigammaln", rtol=1e-5, atol=1e-3)


@kernel
def digamma_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.digamma(x[i])


@kernel
def zeta_each(s: Vector[T.f32], q: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(s.shape[0]):
        out[i] = math.zeta(s[i], q[i])


@kernel
def polygamma_each(n: Vector[T.f32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.polygamma(n[i], x[i])


def test_digamma_zeta_and_polygamma_match_scipy_on_every_device() -> None:
    rng = np.random.default_rng(71)
    positive = grid(1e-3, 200.0, 1000, 72)
    signed = rng.uniform(-6.0, 6.0, 1000).astype(np.float32)
    x = np.concatenate([positive, signed])
    s = rng.uniform(1.05, 20.0, 1000).astype(np.float32)
    q = grid(1e-2, 100.0, 1000, 73)
    order = np.floor(rng.uniform(0.0, 6.0, 1000)).astype(np.float32)
    point = grid(0.1, 50.0, 1000, 74)
    for device in krn.devices():
        out = np.zeros_like(x)
        if launched(device, digamma_each, "digamma", x, out):
            within(out, sp.digamma(x.astype(np.float64)).astype(np.float32), "digamma", rtol=6e-5, atol=1e-2)
        zeta_out = np.zeros_like(s)
        if launched(device, zeta_each, "zeta", s, q, zeta_out):
            within(
                zeta_out,
                sp.zeta(s.astype(np.float64), q.astype(np.float64)).astype(np.float32),
                "zeta",
                rtol=3e-5,
                atol=1e-3,
            )
        poly_out = np.zeros_like(order)
        if launched(device, polygamma_each, "polygamma", order, point, poly_out):
            within(
                poly_out,
                sp.polygamma(order.astype(np.float64), point.astype(np.float64)).astype(np.float32),
                "polygamma",
                rtol=3e-4,
                atol=1e-3,
            )


@kernel
def gamma_symbol_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.Γ(x[i])  # the standard symbol of the gamma function, an alias of math.gamma


def test_the_gamma_symbol_gives_factorials_on_every_device() -> None:
    x = np.arange(2, 10, dtype=np.float32)  # Γ(n + 1) is n!, so these are 1! to 8!
    factorials = np.array([1, 2, 6, 24, 120, 720, 5040, 40320], np.float32)
    for device in krn.devices():
        out = np.zeros_like(x)
        gamma_symbol_each[device](x, out, launch=Items(x.shape[0]))
        np.testing.assert_allclose(out, factorials, rtol=1e-5, err_msg=str(device.target.arch))


def test_digamma_special_values_match_scipy_on_every_device() -> None:
    x = np.array([0.0, -1.0, -2.5, np.inf, 1.0, -0.5], np.float32)
    expected = sp.digamma(x.astype(np.float64)).astype(np.float32)
    for device in krn.devices():
        out = np.zeros_like(x)
        if launched(device, digamma_each, "digamma", x, out):
            np.testing.assert_allclose(out, expected, rtol=6e-5, atol=1e-6, equal_nan=True, err_msg="digamma specials")


@kernel
def zetac_each(s: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(s.shape[0]):
        out[i] = math.zetac(s[i])


@kernel
def zetac64_each(s: Vector[T.f64], out: Vector[T.f64]) -> None:
    for i in items(s.shape[0]):
        out[i] = math.zetac(s[i])


@kernel
def betainccinv_each(a: Vector[T.f32], b: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.betainccinv(a[i], b[i], y[i])


@kernel
def betainccinv64_each(a: Vector[T.f64], b: Vector[T.f64], y: Vector[T.f64], out: Vector[T.f64]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.betainccinv(a[i], b[i], y[i])


def refused_by_name(name: str, kernel_fn, device, *arrays: np.ndarray) -> None:
    """The target refuses `name` by name and gives its remedy, as every refusal must."""
    with pytest.raises(TargetError, match="is not available on") as refused:
        kernel_fn[device](*arrays, launch=Items(arrays[0].size))
    assert name in str(refused.value) and "Instead:" in str(refused.value), str(refused.value)


def test_zetac_matches_scipy_on_every_device() -> None:
    s = np.array(
        [
            -30.5,
            -10.0,
            -3.5,
            -2.0,
            -1.5,
            -1.0,
            -0.5,
            -0.1,
            0.0,
            0.25,
            0.5,
            0.9,
            0.99,
            1.0,
            1.0001,
            1.5,
            2.0,
            3.5,
            5.0,
            10.0,
            20.0,
            60.0,
            200.0,
            np.inf,
            -np.inf,
        ],
        np.float64,
    )
    for device in krn.devices():
        s32 = s.astype(np.float32)
        out = np.zeros_like(s32)
        zetac_each[device](s32, out, launch=Items(s32.size))
        report = error_report(out, sp.zetac(s32.astype(np.float64)), rtol=5e-6, atol=1e-6, name="zetac f32")
        assert report.passed, report
        if Feature.FLOAT64 in device.target.features:
            out64 = np.zeros_like(s)
            zetac64_each[device](s, out64, launch=Items(s.size))
            report = error_report(out64, sp.zetac(s), rtol=1e-13, atol=1e-13, name="zetac f64")
            assert report.passed, report
            large = np.array([-100.5, -150.5, -200.5, -250.5], np.float64)
            out_large = np.zeros_like(large)
            zetac64_each[device](large, out_large, launch=Items(large.size))
            report = error_report(out_large, sp.zetac(large), rtol=3e-13, name="zetac f64 large negative")
            assert report.passed, report
        else:
            refused_by_name("zetac", zetac64_each, device, s, np.zeros_like(s))


def test_betainccinv_matches_scipy_on_every_device() -> None:
    grids = np.meshgrid(
        np.array([0.5, 1.0, 2.0, 5.0, 20.0]),
        np.array([0.5, 1.0, 3.0, 10.0]),
        np.array([1e-3, 0.05, 0.3, 0.7, 0.95]),
        indexing="ij",
    )
    a, b, y = (grid.ravel() for grid in grids)
    for device in krn.devices():
        a32, b32, y32 = a.astype(np.float32), b.astype(np.float32), y.astype(np.float32)
        out = np.zeros_like(a32)
        betainccinv_each[device](a32, b32, y32, out, launch=Items(a32.size))
        want = sp.betainccinv(a32.astype(np.float64), b32.astype(np.float64), y32.astype(np.float64))
        report = error_report(out, want, rtol=1e-5, name="betainccinv f32")
        assert report.passed, report
        if Feature.FLOAT64 in device.target.features:
            out64 = np.zeros_like(a)
            betainccinv64_each[device](a, b, y, out64, launch=Items(a.size))
            report = error_report(out64, sp.betainccinv(a, b, y), rtol=1e-13, name="betainccinv f64")
            assert report.passed, report
        else:
            refused_by_name("betainccinv", betainccinv64_each, device, a, b, y, np.zeros_like(a))
