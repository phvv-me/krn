"""The associated Legendre functions with the Condon-Shortley phase, the spherical (normalized) Legendre functions and
the associated Laguerre polynomial on every device `krn.devices()` lists, against scipy.special in float64 over integer
orders from -4 to 8 (zero for |m| > n, and the negative-order convention of scipy), and over the real line where they
are defined. Float32 runs on every device; each assertion is relative error at most rtol with an absolute floor of
atol."""

import numpy as np
from scipy import special as sp

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.profile import error_report


@kernel
def assoc_legendre_each(n: Vector[T.i32], m: Vector[T.i32], x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.assoc_legendre_p(n[i], m[i], x[i])


@kernel
def sph_legendre_each(n: Vector[T.i32], m: Vector[T.i32], theta: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(n.shape[0]):
        out[i] = math.sph_legendre_p(n[i], m[i], theta[i])


@kernel
def assoc_laguerre_each(x: Vector[T.f32], n: Vector[T.i32], k: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.assoc_laguerre(x[i], n[i], k[i])


def test_associated_legendre_matches_scipy_on_every_device() -> None:
    orders_n, orders_m = np.meshgrid(np.arange(0, 9), np.arange(-4, 9), indexing="ij")
    n = np.repeat(orders_n.ravel().astype(np.int32), 11)
    m = np.repeat(orders_m.ravel().astype(np.int32), 11)
    x = np.tile(np.linspace(-1.0, 1.0, 11, dtype=np.float32), orders_n.size)
    want = np.array(
        [float(np.ravel(sp.assoc_legendre_p(int(a), int(b), float(c)))[0]) for a, b, c in zip(n, m, x, strict=True)]
    )
    theta = np.tile(np.linspace(0.05, 3.05, 11, dtype=np.float32), orders_n.size)
    want_sph = np.array(
        [float(np.ravel(sp.sph_legendre_p(int(a), int(b), float(c)))[0]) for a, b, c in zip(n, m, theta, strict=True)]
    )
    for device in krn.devices():
        out = np.zeros(x.shape, np.float32)
        assoc_legendre_each[device](n, m, x, out, launch=Items(x.size))
        report = error_report(out, want.astype(np.float32), rtol=1e-5, atol=1e-6, name="assoc_legendre_p")
        assert report.passed, report
        out = np.zeros(theta.shape, np.float32)
        sph_legendre_each[device](n, m, theta, out, launch=Items(theta.size))
        report = error_report(out, want_sph.astype(np.float32), rtol=5e-4, atol=1e-6, name="sph_legendre_p")
        assert report.passed, report


def test_associated_laguerre_matches_scipy_on_every_device() -> None:
    x = np.linspace(-2.0, 6.0, 33, dtype=np.float32)
    grid_x = np.tile(x, 6)
    grid_n = np.repeat(np.arange(0, 6, dtype=np.int32), x.size)
    grid_k = np.full(grid_x.size, 1.5, np.float32)
    want = sp.eval_genlaguerre(grid_n, grid_k.astype(np.float64), grid_x.astype(np.float64)).astype(np.float32)
    for device in krn.devices():
        out = np.zeros_like(grid_x)
        assoc_laguerre_each[device](grid_x, grid_n, grid_k, out, launch=Items(grid_x.size))
        report = error_report(out, want, rtol=1e-5, atol=1e-6, name="assoc_laguerre")
        assert report.passed, report


def test_legendre_p_and_absolute_are_the_existing_functions() -> None:
    assert math.legendre_p is math.legendre
    assert math.absolute is math.abs
