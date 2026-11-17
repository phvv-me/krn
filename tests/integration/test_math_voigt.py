"""The Voigt profile of scipy.special on every device `krn.devices()` lists, against scipy.special in float64 over a
grid of x, sigma and gamma that crosses zero, the sign of sigma, the Gaussian (gamma = 0) and Lorentzian (sigma = 0)
limits, and the infinities. Float32 runs everywhere; float64 runs where the target has FLOAT64, and a target without it
refuses the name, which the test asserts by name and by its remedy. Each assertion is relative error at most rtol with
an absolute floor of atol (the floors cover the absolute error of the rational approximation in the far tails)."""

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
def voigt32_each(x: Vector[T.f32], sigma: Vector[T.f32], gamma: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.voigt_profile(x[i], sigma[i], gamma[i])


@kernel
def voigt64_each(x: Vector[T.f64], sigma: Vector[T.f64], gamma: Vector[T.f64], out: Vector[T.f64]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.voigt_profile(x[i], sigma[i], gamma[i])


def grid() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = np.concatenate([np.linspace(-8.0, 8.0, 81), np.array([-30.0, 30.0, 100.0, -0.0, 0.0, np.inf, -np.inf])])
    sigmas = np.array([0.0, 0.5, 1.0, 2.0, -1.0, -0.4, -0.1, -0.05], np.float64)
    gammas = np.array([0.0, 0.1, 1.0, 3.0, 5.0, -1.0, -0.2, 0.7], np.float64)
    gx, gs, gg = np.meshgrid(xs, sigmas, gammas, indexing="ij")
    return gx.ravel(), gs.ravel(), gg.ravel()


def test_voigt_profile_matches_scipy_on_every_device() -> None:
    x, sigma, gamma = grid()
    for device in krn.devices():
        x32, s32, g32 = x.astype(np.float32), sigma.astype(np.float32), gamma.astype(np.float32)
        out = np.zeros_like(x32)
        voigt32_each[device](x32, s32, g32, out, launch=Items(x32.size))
        want = sp.voigt_profile(x32.astype(np.float64), s32.astype(np.float64), g32.astype(np.float64))
        report = error_report(out, want, rtol=5e-3, atol=3e-3, name="voigt_profile f32")
        assert report.passed, report
        if Feature.FLOAT64 in device.target.features:
            out64 = np.zeros_like(x)
            voigt64_each[device](x, sigma, gamma, out64, launch=Items(x.size))
            report = error_report(
                out64, sp.voigt_profile(x, sigma, gamma), rtol=1e-8, atol=1e-5, name="voigt_profile f64"
            )
            assert report.passed, report
        else:
            with pytest.raises(TargetError, match="is not available on") as refused:
                voigt64_each[device](x, sigma, gamma, np.zeros_like(x), launch=Items(x.size))
            assert "voigt_profile" in str(refused.value) and "Instead:" in str(refused.value), str(refused.value)
