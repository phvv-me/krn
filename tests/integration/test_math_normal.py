"""The normal distribution functions, Owen's T and the logistic and logit functions on every device `krn.devices()`
lists, each against scipy.special in float64 over a seeded grid that includes the tails. Float32 runs everywhere;
float64 runs where the target has FLOAT64, and a target without it refuses the name by name, which the test asserts."""

import numpy as np
import pytest
from scipy import special as sp

import krn
from krn import Items, Vector, items, kernel, math
from krn.errors import TargetError
from krn.facts.targets import Feature
from krn.profile import error_report
from krn.types.numbers.floating import fp


@kernel
def ndtr_each[F: fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.ndtr(x[i])


@kernel
def ndtri_each[F: fp](p: Vector[F], out: Vector[F]) -> None:
    for i in items(p.shape[0]):
        out[i] = math.ndtri(p[i])


@kernel
def log_ndtr_each[F: fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.log_ndtr(x[i])


@kernel
def ndtri_exp_each[F: fp](y: Vector[F], out: Vector[F]) -> None:
    for i in items(y.shape[0]):
        out[i] = math.ndtri_exp(y[i])


@kernel
def logit_each[F: fp](p: Vector[F], out: Vector[F]) -> None:
    for i in items(p.shape[0]):
        out[i] = math.logit(p[i])


@kernel
def expit_each[F: fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.expit(x[i])


@kernel
def log_expit_each[F: fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.log_expit(x[i])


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
    """Each finite reference within `rtol` of its size, or `atol` absolutely; NaN and infinities where the reference has
    them."""
    report = error_report(actual, expected, rtol=rtol, atol=atol, name=label)
    assert report.passed, report


def _rounded(values: np.ndarray, dtype: type[np.floating]) -> np.ndarray:
    """The inputs as the kernel receives them: rounded to the dtype, then widened for the float64 reference."""
    return values.astype(dtype).astype(np.float64)


def dtypes(device) -> tuple[type[np.floating], ...]:
    return (np.float32, np.float64) if Feature.FLOAT64 in device.target.features else (np.float32,)


def test_normal_cdf_and_quantile_match_scipy_on_every_device() -> None:
    rng = np.random.default_rng(131)
    x = rng.uniform(-9.0, 9.0, 3000)
    p = np.concatenate(
        [
            np.exp(rng.uniform(np.log(1e-7), np.log(0.5), 2000)),
            1.0 - np.exp(rng.uniform(np.log(1e-7), np.log(0.5), 2000)),
        ]
    )
    for device in krn.devices():
        for dtype in dtypes(device):
            out = np.zeros(x.size, dtype)
            if launched(device, ndtr_each, "ndtr", x.astype(dtype), out):
                within(out, sp.ndtr(_rounded(x, dtype)).astype(dtype), f"ndtr {dtype.__name__}", rtol=1e-5, atol=1e-30)
            out = np.zeros(p.size, dtype)
            if launched(device, ndtri_each, "ndtri", p.astype(dtype), out):
                within(out, sp.ndtri(_rounded(p, dtype)).astype(dtype), f"ndtri {dtype.__name__}", rtol=1e-6, atol=1e-6)


def test_log_ndtr_ndtri_exp_logit_and_logistic_match_scipy_on_every_device() -> None:
    rng = np.random.default_rng(132)
    tail = rng.uniform(-40.0, 40.0, 3000)
    y = -np.exp(rng.uniform(np.log(1e-6), np.log(20.0), 3000))
    q = rng.uniform(0.0, 1.0, 3000)
    for device in krn.devices():
        for dtype in dtypes(device):
            out = np.zeros(tail.size, dtype)
            if launched(device, log_ndtr_each, "log_ndtr", tail.astype(dtype), out):
                within(
                    out,
                    sp.log_ndtr(_rounded(tail, dtype)).astype(dtype),
                    f"log_ndtr {dtype.__name__}",
                    rtol=2e-5,
                    atol=1e-6,
                )
            out = np.zeros(y.size, dtype)
            if launched(device, ndtri_exp_each, "ndtri_exp", y.astype(dtype), out):
                within(
                    out,
                    sp.ndtri_exp(_rounded(y, dtype)).astype(dtype),
                    f"ndtri_exp {dtype.__name__}",
                    rtol=5e-5,
                    atol=1e-6,
                )
            out = np.zeros(q.size, dtype)
            if launched(device, logit_each, "logit", q.astype(dtype), out):
                within(out, sp.logit(_rounded(q, dtype)).astype(dtype), f"logit {dtype.__name__}", rtol=5e-7, atol=1e-6)
            out = np.zeros(tail.size, dtype)
            if launched(device, expit_each, "expit", tail.astype(dtype), out):
                within(
                    out, sp.expit(_rounded(tail, dtype)).astype(dtype), f"expit {dtype.__name__}", rtol=5e-7, atol=1e-30
                )
            if launched(device, log_expit_each, "log_expit", tail.astype(dtype), out):
                within(
                    out,
                    sp.log_expit(_rounded(tail, dtype)).astype(dtype),
                    f"log_expit {dtype.__name__}",
                    rtol=5e-7,
                    atol=1e-6,
                )


@pytest.mark.parametrize("kernel_fn", [ndtr_each, ndtri_each, log_ndtr_each, logit_each])
def test_float64_is_refused_by_name_where_the_target_lacks_it(kernel_fn) -> None:
    for device in krn.devices():
        if Feature.FLOAT64 in device.target.features:
            continue
        with pytest.raises(TargetError, match=r"is not available on .*: f64 operands") as refused:
            kernel_fn[device](np.full(4, 0.5, np.float64), np.zeros(4, np.float64), launch=Items(4))
        assert "Instead:" in str(refused.value), str(refused.value)


@kernel
def owens_t_each[F: fp](h: Vector[F], a: Vector[F], out: Vector[F]) -> None:
    for i in items(h.shape[0]):
        out[i] = math.owens_t(h[i], a[i])


def test_owens_t_matches_scipy_on_every_device() -> None:
    rng = np.random.default_rng(221)
    h = rng.uniform(-6.0, 6.0, 20000).astype(np.float32)
    a = rng.uniform(-3.0, 3.0, 20000).astype(np.float32)
    for device in krn.devices():
        for dtype in dtypes(device):
            out = np.zeros(h.size, dtype)
            if launched(device, owens_t_each, "owens_t", h.astype(dtype), a.astype(dtype), out):
                within(
                    out,
                    sp.owens_t(h.astype(dtype).astype(np.float64), a.astype(dtype).astype(np.float64)).astype(dtype),
                    f"owens_t {dtype.__name__}",
                    rtol=3e-5,
                    atol=1e-6,
                )
