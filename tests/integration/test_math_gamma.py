"""The gamma function, the real-valued log-gamma and the digamma alias psi on every device `krn.devices()` lists,
against scipy.special in float64 over seeded samples of each region of the real line, and the special values. Each
region has its own bound, measured on the device and stated in the function's docstring. loggamma is the real part
log|gamma|, so it is checked against gammaln over every real x, and exp(loggamma) times gammasgn must give gamma.
Float64 runs where the target has FLOAT64, and a target without it refuses the name by name, which the test asserts."""

import numpy as np
from scipy import special as sp

import krn
from krn import Feature, Items, Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError
from krn.profile import error_report


@kernel
def gamma_f32(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.gamma(x[i], method="precise")  # the bounds below are the precise version's


@kernel
def gamma_f64(x: Vector[T.f64], out: Vector[T.f64]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.gamma(x[i])


@kernel
def loggamma_f32(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.loggamma(x[i])


@kernel
def loggamma_f64(x: Vector[T.f64], out: Vector[T.f64]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.loggamma(x[i])


@kernel
def gammasgn_f32(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.gammasgn(x[i])


@kernel
def psi_f32(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.psi(x[i])


def dtypes(device) -> tuple[type[np.floating], ...]:
    return (np.float32, np.float64) if Feature.FLOAT64 in device.target.features else (np.float32,)


def run(device, kernel_fn, name: str, values: np.ndarray) -> np.ndarray | None:
    """The kernel's result on the device, or None when the target refuses `name` by name, which is checked."""
    out = np.zeros_like(values)
    try:
        kernel_fn[device](values, out, launch=Items(values.size))
    except TargetError as error:
        assert name in str(error) and "Instead:" in str(error), str(error)
        return None
    return out


def sample(seed: int, low: float, high: float, count: int = 2000) -> np.ndarray:
    return np.random.default_rng(seed).uniform(low, high, count)


def region_gamma(device, dtype, values: np.ndarray, label: str, rtol: float) -> None:
    x = values.astype(dtype)
    kernel_fn = gamma_f32 if dtype == np.float32 else gamma_f64
    out = run(device, kernel_fn, "gamma", x)
    if out is not None:
        report = error_report(out, sp.gamma(x.astype(np.float64)), rtol=rtol, name=label)
        assert report.passed, (label, dtype.__name__, report)


def test_gamma_matches_scipy_on_each_region_on_every_device() -> None:
    f32_regions = (
        ("(0,1)", sample(1201, 1e-6, 1.0), 1e-6),
        ("[1,2]", sample(1202, 1.0, 2.0), 1e-6),
        ("(2,10]", sample(1203, 2.0, 10.0), 1e-6),
        ("(10,34.5]", sample(1204, 10.0, 34.5), 1.5e-6),
        ("(34.5,36)", sample(1205, 34.5, 36.0, 400), 1.5e-6),
        ("(-1,0)", sample(1206, -1.0, -1e-6), 1e-6),
        ("[-10,-1)", sample(1207, -10.0, -1.0), 3e-6),
        ("[-30,-10)", sample(1208, -30.0, -10.0), 6e-6),
    )
    f64_regions = (
        ("(0,36)", sample(1211, 1e-6, 36.0), 1e-14),
        ("(36,171)", sample(1212, 36.0, 171.0), 5e-13),
        ("(-1,0)", sample(1213, -1.0, -1e-6), 1e-14),
        ("[-10,-1)", sample(1214, -10.0, -1.0), 1e-14),
        ("[-30,-10)", sample(1215, -30.0, -10.0), 2e-14),
    )
    for device in krn.devices():
        for label, values, rtol in f32_regions:
            region_gamma(device, np.float32, values, label, rtol)
        if Feature.FLOAT64 in device.target.features:
            for label, values, rtol in f64_regions:
                region_gamma(device, np.float64, values, label, rtol)


def test_gamma_special_values_match_scipy_on_every_device() -> None:
    values = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, -1.0, -2.0, -5.0, 1.0, 2.0, 3.0, 0.5], np.float64)
    for device in krn.devices():
        for dtype in dtypes(device):
            x = values.astype(dtype)
            kernel_fn = gamma_f32 if dtype == np.float32 else gamma_f64
            out = run(device, kernel_fn, "gamma", x)
            if out is not None:
                report = error_report(out, sp.gamma(x.astype(np.float64)), rtol=1e-6, name="specials")
                assert report.passed, (dtype.__name__, report)


def test_loggamma_is_the_real_part_gammaln_on_every_device() -> None:
    samples = np.concatenate(
        [sample(1221, -34.0, -1e-3), sample(1222, 1e-3, 34.5), np.array([0.0, -0.0, -1.0, -2.0, -5.0, np.inf, -np.inf])]
    )
    for device in krn.devices():
        for dtype in dtypes(device):
            x = samples.astype(dtype)
            kernel_fn = loggamma_f32 if dtype == np.float32 else loggamma_f64
            out = run(device, kernel_fn, "loggamma", x)
            if out is not None:
                report = error_report(out, sp.gammaln(x.astype(np.float64)), name="loggamma")
                assert report.placement_mismatches == 0, (dtype.__name__, report)
                bound = 5e-5 if dtype == np.float32 else 1e-13
                assert report.max_absolute <= bound, (dtype.__name__, report)


def test_gamma_is_exp_loggamma_times_gammasgn_on_every_device() -> None:
    x = sample(1231, -9.5, 9.5, 3000).astype(np.float32)
    x = x[np.abs(x - np.round(x)) > 1e-3]
    for device in krn.devices():
        loggamma = run(device, loggamma_f32, "loggamma", x)
        sign = run(device, gammasgn_f32, "gammasgn", x)
        if loggamma is None or sign is None:
            continue
        gamma = np.exp(loggamma.astype(np.float64)) * sign.astype(np.float64)
        expected = sp.gamma(x.astype(np.float64))
        report = error_report(gamma, expected, rtol=5e-5, name="gamma from loggamma")
        assert report.passed, report


def test_psi_is_digamma_on_every_device() -> None:
    x = np.concatenate([sample(1241, 1e-3, 30.0, 2000), sample(1242, -20.0, -0.1, 500)]).astype(np.float32)
    x = x[np.abs(x - np.round(x)) > 1e-3]
    for device in krn.devices():
        out = run(device, psi_f32, "psi", x)
        if out is not None:
            report = error_report(out, sp.psi(x.astype(np.float64)), rtol=6e-5, atol=1e-2, name="psi")
            assert report.passed, report
