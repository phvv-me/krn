"""The real Lambert W branches and the Wright omega function on every device `krn.devices()` lists, against scipy
in float64: the principal branch on [-1/e, 20], the branch k = -1 on [-1/e, 0) with its zero at minus infinity, and
Wright omega on [-30, 30]. Float32 runs everywhere; float64 runs where the target has FLOAT64, and a target without it
refuses the name, which the test asserts by name and by its remedy."""

import numpy as np
import pytest
from scipy import special as sp

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import Feature
from krn.profile import error_report


@kernel
def lambertw32_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.lambertw(x[i])


@kernel
def lambertw_minus_one32_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.lambertw_minus_one(x[i])


@kernel
def wrightomega32_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.wrightomega(x[i])


@kernel
def lambertw64_each(x: Vector[T.f64], out: Vector[T.f64]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.lambertw(x[i])


@kernel
def wrightomega64_each(x: Vector[T.f64], out: Vector[T.f64]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.wrightomega(x[i])


def test_lambert_w_and_wright_omega_match_scipy_on_every_device() -> None:
    principal = np.concatenate([np.linspace(-0.3678, 0.0, 81), np.linspace(0.0, 20.0, 81)]).astype(np.float32)
    minus_one = np.linspace(-0.3678, -1e-4, 81).astype(np.float32)
    minus_one = np.concatenate([minus_one, np.array([0.0], np.float32)])
    omega = np.linspace(-30.0, 30.0, 241).astype(np.float32)
    for device in krn.devices():
        out = np.zeros_like(principal)
        lambertw32_each[device](principal, out, launch=Items(principal.size))
        want = sp.lambertw(principal.astype(np.float64), 0).real.astype(np.float32)
        report = error_report(out, want, rtol=3e-6, atol=1e-6, name="lambertw f32")
        assert report.passed, report
        out = np.zeros_like(minus_one)
        lambertw_minus_one32_each[device](minus_one, out, launch=Items(minus_one.size))
        want = sp.lambertw(minus_one.astype(np.float64), -1).real.astype(np.float32)
        report = error_report(out, want, rtol=3e-6, atol=1e-6, name="lambertw_minus_one f32")
        assert report.passed, report
        out = np.zeros_like(omega)
        wrightomega32_each[device](omega, out, launch=Items(omega.size))
        report = error_report(
            out, sp.wrightomega(omega.astype(np.float64)).astype(np.float32), rtol=1e-5, name="wrightomega f32"
        )
        assert report.passed, report
        if Feature.FLOAT64 in device.target.features:
            principal64 = principal.astype(np.float64)
            out64 = np.zeros_like(principal64)
            lambertw64_each[device](principal64, out64, launch=Items(principal64.size))
            report = error_report(out64, sp.lambertw(principal64, 0).real, rtol=1e-14, atol=1e-14, name="lambertw f64")
            assert report.passed, report
            omega64 = omega.astype(np.float64)
            out64 = np.zeros_like(omega64)
            wrightomega64_each[device](omega64, out64, launch=Items(omega64.size))
            report = error_report(out64, sp.wrightomega(omega64), rtol=1e-13, name="wrightomega f64")
            assert report.passed, report
        else:
            with pytest.raises(TargetError, match="is not available on") as refused:
                wrightomega64_each[device](omega.astype(np.float64), np.zeros(omega.size), launch=Items(omega.size))
            assert "wrightomega" in str(refused.value) and "Instead:" in str(refused.value), str(refused.value)
