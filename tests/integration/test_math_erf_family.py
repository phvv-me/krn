"""The inverse error functions, the scaled complementary error function, Dawson's integral and erfi on every device
`krn.devices()` lists, each against scipy.special in float64: a seeded grid, the tails of erfinv and erfcinv (where the
complement is small), and the special values. Float32 runs everywhere; float64 runs where the target has FLOAT64, and a
target without it refuses the name by name, which the test asserts."""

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
def erfinv_each[F: fp](y: Vector[F], out: Vector[F]) -> None:
    for i in items(y.shape[0]):
        out[i] = math.erfinv(y[i])


@kernel
def erfcinv_each[F: fp](y: Vector[F], out: Vector[F]) -> None:
    for i in items(y.shape[0]):
        out[i] = math.erfcinv(y[i])


@kernel
def erfcx_each[F: fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.erfcx(x[i])


def launched(device, kernel_fn, name: str, *arrays: np.ndarray) -> bool:
    """Launch over the first array. True when it ran; False when the target refuses `name` by name, which is checked to
    name the feature and its way out. No numeric result is claimed for a refused name."""
    try:
        kernel_fn[device](*arrays, launch=Items(arrays[0].size))
    except TargetError as error:
        assert name in str(error) and "Instead:" in str(error), str(error)
        return False
    return True


def within(actual: np.ndarray, expected: np.ndarray, label: str, rtol: float) -> None:
    """Each finite reference within `rtol` of its size; NaN exactly where the reference is NaN; infinities equal."""
    report = error_report(actual, expected, rtol=rtol, name=label)
    assert report.passed, report


def dtypes(device) -> tuple[type[np.floating], ...]:
    return (np.float32, np.float64) if Feature.FLOAT64 in device.target.features else (np.float32,)


def test_erfinv_matches_scipy_on_every_device() -> None:
    rng = np.random.default_rng(111)
    body = rng.uniform(-0.999, 0.999, 4000)
    tail = np.concatenate([1.0 - np.exp(rng.uniform(-14, -0.7, 2000)), -(1.0 - np.exp(rng.uniform(-14, -0.7, 2000)))])
    for device in krn.devices():
        for dtype in dtypes(device):
            for y in (body.astype(dtype), tail.astype(dtype)):
                out = np.zeros_like(y)
                if launched(device, erfinv_each, "erfinv", y, out):
                    within(out, sp.erfinv(y.astype(np.float64)).astype(dtype), f"erfinv {dtype.__name__}", rtol=1e-6)


def test_erfcinv_matches_scipy_on_every_device() -> None:
    c = np.exp(np.random.default_rng(112).uniform(np.log(1e-6), np.log(1.9), 4000))
    for device in krn.devices():
        for dtype in dtypes(device):
            y = c.astype(dtype)
            out = np.zeros_like(y)
            if launched(device, erfcinv_each, "erfcinv", y, out):
                within(out, sp.erfcinv(y.astype(np.float64)).astype(dtype), f"erfcinv {dtype.__name__}", rtol=1e-6)


def test_erfcx_matches_scipy_on_every_device() -> None:
    rng = np.random.default_rng(113)
    x = np.concatenate([rng.uniform(-3.0, 2.0, 2000), rng.uniform(2.0, 60.0, 2000)])
    for device in krn.devices():
        for dtype in dtypes(device):
            xs = x.astype(dtype)
            out = np.zeros_like(xs)
            if launched(device, erfcx_each, "erfcx", xs, out):
                within(out, sp.erfcx(xs.astype(np.float64)).astype(dtype), f"erfcx {dtype.__name__}", rtol=2e-6)


def test_special_values_match_scipy_on_every_device() -> None:
    y = np.array([0.0, 1.0, -1.0, 1.5, np.nan], np.float32)
    c = np.array([0.0, 2.0, 1.0, 2.5, np.nan], np.float32)
    x = np.array([-30.0, 0.0, 2.0, 100.0, np.inf, np.nan], np.float32)
    for device in krn.devices():
        out = np.zeros_like(y)
        if launched(device, erfinv_each, "erfinv", y, out):
            within(out, sp.erfinv(y.astype(np.float64)).astype(np.float32), "erfinv specials", rtol=1e-6)
        out = np.zeros_like(c)
        if launched(device, erfcinv_each, "erfcinv", c, out):
            within(out, sp.erfcinv(c.astype(np.float64)).astype(np.float32), "erfcinv specials", rtol=1e-6)
        out = np.zeros_like(x)
        if launched(device, erfcx_each, "erfcx", x, out):
            within(out, sp.erfcx(x.astype(np.float64)).astype(np.float32), "erfcx specials", rtol=2e-6)


@pytest.mark.parametrize("kernel_fn", [erfinv_each, erfcinv_each, erfcx_each])
def test_float64_is_refused_by_name_where_the_target_lacks_it(kernel_fn) -> None:
    for device in krn.devices():
        if Feature.FLOAT64 in device.target.features:
            continue
        with pytest.raises(TargetError, match=r"is not available on .*: f64 operands") as refused:
            kernel_fn[device](np.full(4, 0.5, np.float64), np.zeros(4, np.float64), launch=Items(4))
        assert "Instead:" in str(refused.value), str(refused.value)


@kernel
def dawsn_each[F: fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.dawsn(x[i])


@kernel
def erfi_each[F: fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.erfi(x[i])


def test_dawsn_and_erfi_match_scipy_on_every_device() -> None:
    rng = np.random.default_rng(211)
    wide = rng.uniform(-20.0, 20.0, 3000).astype(np.float32)
    narrow = rng.uniform(-6.0, 6.0, 3000).astype(np.float32)
    for device in krn.devices():
        for dtype in dtypes(device):
            out = np.zeros(wide.size, dtype)
            if launched(device, dawsn_each, "dawsn", wide.astype(dtype), out):
                within(
                    out,
                    sp.dawsn(wide.astype(dtype).astype(np.float64)).astype(dtype),
                    f"dawsn {dtype.__name__}",
                    rtol=2e-6,
                )
            out = np.zeros(narrow.size, dtype)
            if launched(device, erfi_each, "erfi", narrow.astype(dtype), out):
                within(
                    out,
                    sp.erfi(narrow.astype(dtype).astype(np.float64)).astype(dtype),
                    f"erfi {dtype.__name__}",
                    rtol=5e-6,
                )
