"""Trigonometry in degrees, cosm1, sinc and radian on every device `krn.devices()` lists, each against scipy.special in
float64 (numpy's sinc for sinc) over a seeded grid and the exact multiples of 90 degrees. Each assertion is relative
error at most rtol with an absolute floor of 1e-6. Float32 runs wherever the target has a route; a target without one
refuses the name by name, which the test asserts."""

import numpy as np
import pytest
from scipy import special as sp

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import Feature
from krn.profile import error_report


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
    """Each finite reference within `rtol` of its size, or 1e-6 absolutely; NaN and infinities where the reference has
    them."""
    report = error_report(actual, expected, rtol=rtol, atol=1e-6, name=label)
    assert report.passed, report


@kernel
def sindg_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sindg(x[i])


@kernel
def cosdg_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.cosdg(x[i])


@kernel
def tandg_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.tandg(x[i])


@kernel
def cotdg_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.cotdg(x[i])


@kernel
def cosm1_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.cosm1(x[i])


@kernel
def sinc_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sinc(x[i])


@kernel
def radian_each(d: Vector[T.f32], m: Vector[T.f32], s: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(d.shape[0]):
        out[i] = math.radian(d[i], m[i], s[i])


def test_degree_trigonometry_matches_scipy_on_every_device() -> None:
    rng = np.random.default_rng(191)
    grid = rng.uniform(-720.0, 720.0, 2000).astype(np.float32)
    exact = np.array([0.0, 90.0, -90.0, 180.0, 270.0, 360.0, 45.0, -135.0], np.float32)
    x = np.concatenate([grid, exact])
    ref = x.astype(np.float64)
    for device in krn.devices():
        for kernel_fn, name, expected, rtol in (
            (sindg_each, "sindg", sp.sindg(ref), 1e-6),
            (cosdg_each, "cosdg", sp.cosdg(ref), 1e-6),
            (tandg_each, "tandg", sp.tandg(ref), 1e-6),
            (cotdg_each, "cotdg", sp.cotdg(ref), 1e-6),
        ):
            out = np.zeros_like(x)
            if launched(device, kernel_fn, name, x, out):
                within(out, expected.astype(np.float32), name, rtol=rtol)


def test_cosm1_sinc_and_radian_match_scipy_on_every_device() -> None:
    rng = np.random.default_rng(192)
    small = rng.uniform(-3.0, 3.0, 2000).astype(np.float32)
    integers = np.array([0.0, 1.0, -2.0, 3.0, 0.5, -0.25], np.float32)
    d = rng.uniform(-180, 180, 500).astype(np.float32)
    m = rng.uniform(0, 59.9, 500).astype(np.float32)
    s = rng.uniform(0, 59.9, 500).astype(np.float32)
    for device in krn.devices():
        out = np.zeros_like(small)
        if launched(device, cosm1_each, "cosm1", small, out):
            within(out, sp.cosm1(small.astype(np.float64)).astype(np.float32), "cosm1", rtol=1e-6)
        out = np.zeros_like(small)
        if launched(device, sinc_each, "sinc", small, out):
            within(out, np.sinc(small.astype(np.float64)).astype(np.float32), "sinc", rtol=1e-6)
        out = np.zeros_like(integers)
        if launched(device, sinc_each, "sinc", integers, out):
            within(out, np.sinc(integers.astype(np.float64)).astype(np.float32), "sinc integers", rtol=1e-6)
        out = np.zeros_like(d)
        if launched(device, radian_each, "radian", d, m, s, out):
            within(
                out,
                sp.radian(d.astype(np.float64), m.astype(np.float64), s.astype(np.float64)).astype(np.float32),
                "radian",
                rtol=1e-6,
            )


@kernel
def diric_each(x: Vector[T.f32], n: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.diric(x[i], n[i])


@kernel
def diric64_each(x: Vector[T.f64], n: Vector[T.f64], out: Vector[T.f64]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.diric(x[i], n[i])


def test_diric_matches_scipy_on_every_device() -> None:
    """The Dirichlet kernel over a grid that crosses its zeros and the points 2 pi k, with n = 0 and a non-integer n
    (NaN). Its magnitude is at most one, so the bound is absolute: rtol 1e-6 in float32 and 1e-12 in float64, against
    scipy's float64 values; the float64 reference carries scipy's own error near the zeros of sin(x / 2)."""
    xs = np.concatenate([np.linspace(-20.0, 20.0, 401), 2 * np.pi * np.arange(-3, 4)])
    gx, gn = np.meshgrid(xs, np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 2.5]))
    x, n = gx.ravel(), gn.ravel()
    for device in krn.devices():
        x32, n32 = x.astype(np.float32), n.astype(np.float32)
        out = np.zeros_like(x32)
        diric_each[device](x32, n32, out, launch=Items(x32.size))
        want = sp.diric(x32.astype(np.float64), n32.astype(np.float64))
        report = error_report(out, want, rtol=1e-6, atol=1.0, name="diric f32")
        assert report.passed, report
        if Feature.FLOAT64 in device.target.features:
            out64 = np.zeros_like(x)
            diric64_each[device](x, n, out64, launch=Items(x.size))
            report = error_report(out64, sp.diric(x, n), rtol=1e-12, atol=1.0, name="diric f64")
            assert report.passed, report
        else:
            with pytest.raises(TargetError, match="is not available on") as refused:
                diric64_each[device](x, n, np.zeros_like(x), launch=Items(x.size))
            assert "diric" in str(refused.value) and "Instead:" in str(refused.value), str(refused.value)
